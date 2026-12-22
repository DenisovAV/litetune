package dev.litetune.runner

import android.os.Build
import android.os.Process
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.security.MessageDigest

/**
 * litetune's Android device runner (litetune.device_runner's contract, schema
 * `litetune.device-run/1`): one EmbeddingGemma 2 file, the inputs a spec names, LiteRT-LM's
 * EmbeddingEngine C API from flutter_edge_ai's native-v0.21.0 libLiteRtLm.so on the phone's
 * CPU or Qualcomm NPU; or, with spec kind "generate", an LLM file `convert --npu` wrote, through
 * the same library's Engine and Conversation C API (`generate`, below).
 *
 *     am instrument -w -e class dev.litetune.runner.DeviceRunTest -e spec <spec.json> \
 *         dev.litetune.runner.test/androidx.test.runner.AndroidJUnitRunner
 *
 * spec: {model, kind: "texts"|"images", prefix, texts | images: [{file, sha256}], images_dir,
 * vision_tokens, backend, vision_backend, threads, max_input_length, out_name, runtime}.
 * Writes vectors.bin and run.json into the app's external files directory, out/<out_name>/;
 * a refusal is {"error"} in run.json and no vectors.bin. Every input is embedded with
 * normalize on, special tokens on, overflow ERROR, as litetune's Windows runner and the
 * measured harnesses do; each vector is normalised again in double before it is written, and
 * the engine's own L2 norm of it is recorded first (`raw_norms`), so the host can tell an engine
 * that stopped normalising. run.json also carries the sha256 of the spec file as read
 * (`spec_sha256`) and its `run_id`, so the host accepts only the output of its own spec, and
 * the name, bytes and sha256 of every file in the app's native directory (`native_files`):
 * the DSP loads the HTP Skel from there, and no process map of this one lists it.
 */
@RunWith(AndroidJUnit4::class)
class DeviceRunTest {
    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private val args = InstrumentationRegistry.getArguments()

    class Refused(message: String) : Exception(message)

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    /** Every shared library mapped into this process that came from the app's native
     * directory or is named like LiteRT, QNN or FastRPC: path, bytes, sha256. */
    private fun loadedLibraries(nativeDir: String): JSONArray {
        val paths = File("/proc/self/maps").readLines()
            .mapNotNull { line -> line.split(Regex("\\s+"), 6).getOrNull(5)?.trim() }
            .filter { it.endsWith(".so") }
            .toSortedSet()
        val out = JSONArray()
        for (path in paths) {
            val name = File(path).name.lowercase()
            val watched = path.startsWith("$nativeDir/") || name.startsWith("liblitert") ||
                name.startsWith("libqnn") || name.contains("cdsprpc") || name.startsWith("libgemma")
            if (!watched) continue
            val o = JSONObject().put("path", path)
            try {
                val f = File(path)
                o.put("bytes", f.length()).put("sha256", sha256(f))
            } catch (e: Exception) {
                o.put("error", e.toString())
            }
            out.put(o)
        }
        return out
    }

    /** Every file in the app's native directory: name, bytes, sha256. */
    private fun nativeFiles(nativeDir: String): JSONArray {
        val out = JSONArray()
        for (f in (File(nativeDir).listFiles() ?: emptyArray()).sortedBy { it.name }) {
            if (!f.isFile) continue
            val o = JSONObject().put("name", f.name).put("bytes", f.length())
            try {
                o.put("sha256", sha256(f))
            } catch (e: Exception) {
                o.put("error", e.toString())
            }
            out.put(o)
        }
        return out
    }

    private fun rawNorm(values: FloatArray): Double {
        var sum = 0.0
        for (v in values) sum += v.toDouble() * v.toDouble()
        return Math.sqrt(sum)
    }

    private fun normalised(values: FloatArray): DoubleArray? {
        if (values.any { !it.isFinite() }) return null
        var sum = 0.0
        for (v in values) sum += v.toDouble() * v.toDouble()
        val norm = Math.sqrt(sum)
        if (!(norm.isFinite() && norm > 0)) return null
        return DoubleArray(values.size) { values[it] / norm }
    }

    @Test
    fun run() {
        val specPath = args.getString("spec") ?: error("no -e spec")
        val specBytes = File(specPath).readBytes()
        val spec = JSONObject(String(specBytes, Charsets.UTF_8))
        val out = File(ctx.getExternalFilesDir(null), "out/" + spec.getString("out_name"))
        out.deleteRecursively()
        out.mkdirs()
        val report = JSONObject().put("spec_sha256", sha256(specBytes))
            .put("run_id", spec.optString("run_id"))
        try {
            if (spec.getString("kind") == "generate") generate(spec, out, report)
            else run(spec, out, report)
        } catch (e: Refused) {
            report.put("error", e.message)
        } catch (e: Throwable) {
            Log.e(TAG, "run failed", e)
            report.put("error", e.toString() + "\n" + Log.getStackTraceString(e).take(1500))
        }
        if (report.has("error")) {
            File(out, "vectors.bin").delete()
            File(out, GENERATIONS).delete()
        }
        File(out, "run.json").writeText(report.toString(1))
        Log.i(TAG, "run.json written: error=" + report.optString("error", "none"))
    }

    private fun run(spec: JSONObject, out: File, report: JSONObject) {
        val kind = spec.getString("kind")
        val backend = spec.getString("backend")
        val vision = if (kind == "images") spec.optString("vision_backend", backend) else ""
        val threads = spec.optInt("threads", 4)
        val nativeDir = ctx.applicationInfo.nativeLibraryDir
        report.put("schema", SCHEMA).put("kind", kind).put("backend", backend)
            .put("vision_backend", if (kind == "images") vision else JSONObject.NULL)
            .put("threads", if (backend == "cpu") threads else JSONObject.NULL)
            .put("native", nativeDir).put("runtime", spec.optJSONObject("runtime") ?: JSONObject())
            .put("pid", Process.myPid())
            .put("host", JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
                .put("device", Build.DEVICE).put("soc_manufacturer", Build.SOC_MANUFACTURER)
                .put("soc_model", Build.SOC_MODEL).put("sdk", Build.VERSION.SDK_INT)
                .put("fingerprint", Build.FINGERPRINT))
        val model = File(spec.getString("model"))
        report.put("model", JSONObject().put("path", model.path).put("bytes", model.length())
            .put("sha256", sha256(model)))
        val maxLen = spec.getInt("max_input_length")
        val tokens = if (kind == "images") spec.getInt("vision_tokens") else 0
        val cache = File(ctx.cacheDir, "litetune-" + spec.getString("out_name")).apply {
            deleteRecursively(); mkdirs()
        }
        val settings = JSONObject().put("max_input_length", maxLen).put("normalize", true)
            .put("insert_special_tokens", true).put("input_overflow_strategy", "ERROR")
            .put("cache_dir", cache.path)
        if (kind == "images") settings.put("vision_tokens_per_image", tokens)
        val started = SystemClock.elapsedRealtimeNanos()
        val h = Capi.create("$nativeDir/libLiteRtLm.so", model.path, backend, vision, nativeDir,
            cache.path, if (backend == "cpu") threads else 0, maxLen, tokens)
        report.put("load_ms", Math.round((SystemClock.elapsedRealtimeNanos() - started) / 1e5) / 10.0)
        report.put("settings", settings)
        if (h == 0L) throw Refused("the runtime did not build the engine: " + Capi.lastError())

        val count: Int
        val given: (Int) -> ByteArray
        val embed: (ByteArray) -> FloatArray?
        if (kind == "images") {
            val items = spec.getJSONArray("images")
            val dir = File(spec.getString("images_dir"))
            count = items.length()
            given = { i ->
                val item = items.getJSONObject(i)
                val data = File(dir, item.getString("file")).readBytes()
                val found = sha256(data)
                if (found != item.getString("sha256")) {
                    throw Refused("${item.getString("file")} hashes to $found, not the " +
                        "${item.getString("sha256")} its row names")
                }
                data
            }
            embed = { data -> Capi.embedImage(h, data) }
        } else {
            val texts = spec.getJSONArray("texts")
            val prefix = spec.getString("prefix")
            count = texts.length()
            given = { i -> (prefix + texts.getString(i)).toByteArray(Charsets.UTF_8) }
            embed = { data -> Capi.embed(h, data) }
        }
        val times = JSONArray()
        val rawNorms = JSONArray()
        var dim = 0
        val vectors = File(out, "vectors.bin")
        try {
            FileOutputStream(vectors).use { stream ->
                if (count > 0) {
                    val data = given(0)
                    var t = SystemClock.elapsedRealtimeNanos()
                    val first = embed(data)
                    val firstMs = (SystemClock.elapsedRealtimeNanos() - t) / 1e6
                    t = SystemClock.elapsedRealtimeNanos()
                    val second = embed(data)
                    val secondMs = (SystemClock.elapsedRealtimeNanos() - t) / 1e6
                    report.put("repeat", JSONObject().put("first_ms", firstMs).put("second_ms", secondMs)
                        .put("identical", first != null && second != null && first.contentEquals(second)))
                }
                for (i in 0 until count) {
                    val data = given(i)
                    val t = SystemClock.elapsedRealtimeNanos()
                    val values = embed(data)
                    times.put((SystemClock.elapsedRealtimeNanos() - t) / 1e6)
                    if (values == null) throw Refused("the engine refused input $i: " + Capi.lastError())
                    val unit = normalised(values)
                        ?: throw Refused("input $i's vector has a non-finite value or a zero norm")
                    rawNorms.put(rawNorm(values))
                    if (dim == 0) dim = unit.size
                    else if (unit.size != dim) throw Refused("input $i's vector has ${unit.size} values, not $dim")
                    val row = ByteBuffer.allocate(dim * 4).order(ByteOrder.LITTLE_ENDIAN)
                    for (x in unit) row.putFloat(x.toFloat())
                    stream.write(row.array())
                }
            }
            report.put("rows", count).put("dim", dim).put("ms", times).put("raw_norms", rawNorms)
                .put("seconds", Math.round((SystemClock.elapsedRealtimeNanos() - started) / 1e8) / 10.0)
            // While the engine is alive: deleting it may unload the dispatch and QNN libraries.
            report.put("libraries", loadedLibraries(nativeDir))
            report.put("native_files", nativeFiles(nativeDir))
        } finally {
            Capi.destroy(h)
        }
    }

    /** `bytes` as UTF-8, or null when they are not valid UTF-8 (no replacement characters). */
    private fun utf8(bytes: ByteArray): String? = try {
        Charsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .decode(ByteBuffer.wrap(bytes)).toString()
    } catch (e: CharacterCodingException) {
        null
    }

    /** `text` tokenized the way prefill tokenizes it: a leading start-token string becomes the
     * start token's id (rendering.py's `prefill_ids`, mirrored on the same runtime). */
    private fun prefillIds(h: Long, bos: Int, bosText: ByteArray?, text: ByteArray): IntArray {
        if (bos >= 0 && bosText != null && bosText.isNotEmpty() && text.size >= bosText.size &&
            text.copyOfRange(0, bosText.size).contentEquals(bosText)) {
            val rest = Llm.tokenize(h, text.copyOfRange(bosText.size, text.size))
                ?: throw Refused("the runtime did not tokenize a rendering: " + Llm.lastError())
            return intArrayOf(bos) + rest
        }
        return Llm.tokenize(h, text)
            ?: throw Refused("the runtime did not tokenize a rendering: " + Llm.lastError())
    }

    /**
     * An LLM bundle on the NPU (spec kind "generate"): {model, prompts, tools_json (the
     * declarations as the host serialised them, or null), constrained, max_num_tokens,
     * max_output_tokens, mark, out_name, run_id, runtime}.
     *
     * First every prompt is rendered through the bundle's template as a first turn and
     * tokenized the way prefill does, on one conversation, as litetune's host rendering check
     * does (rendering.py, `runtime_ids`). Then each prompt gets a conversation of its own and
     * is sent once, with top_k 1, `max_output_tokens`, the declarations and constrained
     * decoding as given; the reply is the runtime's JSON of the message, kept whole for the host
     * to read. Before and after each send a logcat line "<mark> started|finished prompt <i>",
     * so the host can read the runtime's own lines about one prompt. Writes generations.jsonl,
     * one row per prompt in order: {index, rendered, render_error, ids, reply (null: none),
     * conversation_error, send_error, benchmark, benchmark_error, ms}; and run.json, which
     * carries `conversation_refused` when the runtime would not create a conversation at all.
     */
    private fun generate(spec: JSONObject, out: File, report: JSONObject) {
        val backend = spec.getString("backend")
        val nativeDir = ctx.applicationInfo.nativeLibraryDir
        report.put("schema", SCHEMA).put("kind", "generate").put("backend", backend)
            .put("native", nativeDir).put("runtime", spec.optJSONObject("runtime") ?: JSONObject())
            .put("pid", Process.myPid())
            .put("host", JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
                .put("device", Build.DEVICE).put("soc_manufacturer", Build.SOC_MANUFACTURER)
                .put("soc_model", Build.SOC_MODEL).put("sdk", Build.VERSION.SDK_INT)
                .put("fingerprint", Build.FINGERPRINT))
        val model = File(spec.getString("model"))
        report.put("model", JSONObject().put("path", model.path).put("bytes", model.length())
            .put("sha256", sha256(model)))
        val maxNumTokens = spec.getInt("max_num_tokens")
        val maxOut = spec.getInt("max_output_tokens")
        val tools = if (spec.isNull("tools_json")) null
            else spec.getString("tools_json").toByteArray(Charsets.UTF_8)
        val constrained = spec.getBoolean("constrained")
        val mark = spec.getString("mark")
        val prompts = spec.getJSONArray("prompts")
        val cache = File(ctx.cacheDir, "litetune-" + spec.getString("out_name")).apply {
            deleteRecursively(); mkdirs()
        }
        report.put("settings", JSONObject().put("max_num_tokens", maxNumTokens)
            .put("max_output_tokens", maxOut).put("sampler", "TOP_K, top_k 1")
            .put("tools", tools != null).put("constrained", constrained).put("cache_dir", cache.path))
        val started = SystemClock.elapsedRealtimeNanos()
        val h = Llm.create("$nativeDir/libLiteRtLm.so", model.path, backend, nativeDir, cache.path,
            maxNumTokens)
        report.put("load_ms", Math.round((SystemClock.elapsedRealtimeNanos() - started) / 1e5) / 10.0)
        if (h == 0L) throw Refused("the runtime did not build the engine: " + Llm.lastError())
        // From here on LiteRT-LM logs warnings and errors only, so that a run of hundreds of
        // prompts is less likely to push the lines written while the engine was built out of
        // logcat's ring buffer before the host reads it.
        Llm.setLogLevel(3)
        try {
            val bos = Llm.startToken(h)
            // -2 is a failed call, not an absent start token: read as absent, every rendering
            // comparison would run on a session prefix the runtime may not use.
            if (bos == -2) throw Refused("the runtime did not give its start token: " + Llm.lastError())
            val bosText = if (bos >= 0) {
                Llm.detokenize(h, intArrayOf(bos))
                    ?: throw Refused("the runtime did not detokenize its start token: " + Llm.lastError())
            } else null
            // A session puts the start token first on a first turn when it is a valid id
            // (rendering.py's `session_prefix`).
            val prefix = if (bos >= 0 && bosText != null && bosText.isNotEmpty()) intArrayOf(bos)
                else IntArray(0)
            report.put("start_token", if (bos >= 0) bos else JSONObject.NULL)
                .put("session_prefix_tokens", prefix.size)
            val messages = Array(prompts.length()) { i ->
                JSONObject().put("role", "user").put("content", prompts.getString(i)).toString()
                    .toByteArray(Charsets.UTF_8)
            }
            // Rendering reads the conversation's history and never adds to it, so one
            // conversation renders every prompt as the first turn it would be.
            val renderer = Llm.conversation(h, tools, constrained, 1)
            if (renderer == 0L) {
                val why = Llm.lastError()
                report.put("conversation_refused", why)
                throw Refused("the runtime did not create a conversation: $why")
            }
            val rendered = ArrayList<String>()
            val renderErrors = ArrayList<String?>()
            val ids = ArrayList<IntArray>()
            try {
                for (m in messages) {
                    val r = Llm.render(renderer, m)
                    val text = r?.let { utf8(it) }
                    renderErrors.add(when {
                        r == null -> Llm.lastError()
                        text == null -> "the rendering is not valid UTF-8"
                        else -> null
                    })
                    rendered.add(text ?: "")
                    ids.add(if (r == null || r.isEmpty()) IntArray(0) else prefix + prefillIds(h, bos, bosText, r))
                }
            } finally {
                Llm.closeConversation(renderer)
            }
            val generated = File(out, GENERATIONS)
            val times = JSONArray()
            FileOutputStream(generated).bufferedWriter(Charsets.UTF_8).use { writer ->
                for (i in messages.indices) {
                    Log.i(TAG, "$mark started prompt $i")
                    val t = SystemClock.elapsedRealtimeNanos()
                    val conv = Llm.conversation(h, tools, constrained, maxOut)
                    var reply: String? = null
                    var bench: String? = null
                    var convError: String? = null
                    var sendError: String? = null
                    var benchError: String? = null
                    if (conv == 0L) {
                        convError = Llm.lastError()
                    } else {
                        try {
                            val raw = Llm.send(conv, messages[i])
                            if (raw == null) sendError = Llm.lastError()
                            else reply = utf8(raw) ?: run { sendError = "the reply is not valid UTF-8"; null }
                            bench = Llm.benchmark(conv)
                            if (bench == null) benchError = Llm.lastError()
                        } finally {
                            Llm.closeConversation(conv)
                        }
                    }
                    val ms = (SystemClock.elapsedRealtimeNanos() - t) / 1e6
                    Log.i(TAG, "$mark finished prompt $i")
                    times.put(ms)
                    val benchJson = bench?.let {
                        try { JSONObject(it) } catch (e: Exception) {
                            benchError = "the benchmark is not JSON: $e"; null
                        }
                    }
                    val row = JSONObject().put("index", i)
                        .put("rendered", rendered[i])
                        .put("render_error", renderErrors[i] ?: JSONObject.NULL)
                        .put("ids", JSONArray(ids[i].toList()))
                        .put("reply", reply ?: JSONObject.NULL)
                        .put("conversation_error", convError ?: JSONObject.NULL)
                        .put("send_error", sendError ?: JSONObject.NULL)
                        .put("benchmark", benchJson ?: JSONObject.NULL)
                        .put("benchmark_error", benchError ?: JSONObject.NULL)
                        .put("ms", ms)
                    writer.write(row.toString())
                    writer.write("\n")
                }
            }
            report.put("rows", messages.size).put("ms", times)
                .put("seconds", Math.round((SystemClock.elapsedRealtimeNanos() - started) / 1e8) / 10.0)
            // While the engine is alive: deleting it may unload the dispatch and QNN libraries.
            report.put("libraries", loadedLibraries(nativeDir))
            report.put("native_files", nativeFiles(nativeDir))
        } finally {
            Llm.destroy(h)
        }
    }

    companion object {
        const val GENERATIONS = "generations.jsonl"
        const val SCHEMA = "litetune.device-run/1"
        const val TAG = "litetune-runner"
    }
}
