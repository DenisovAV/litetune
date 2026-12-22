package dev.litetune.runner

/** LiteRT-LM's Engine and Conversation C API through llm_shim.cpp. Text crosses as UTF-8
 * bytes. */
object Llm {
    init { System.loadLibrary("litetune_runner_capi") }
    @JvmStatic external fun lastError(): String
    /** 0 on failure (lastError() says why). */
    @JvmStatic external fun create(lib: String, model: String, backend: String, dispatchDir: String,
                                   cacheDir: String, maxNumTokens: Int): Long
    @JvmStatic external fun destroy(handle: Long)
    /** LiteRT-LM's minimum log severity, numbered as c/engine.h's LiteRtLmLogSeverity:
     * 0 VERBOSE, 1 DEBUG, 2 INFO, 3 WARNING, 4 ERROR, 5 FATAL, 1000 SILENT. */
    @JvmStatic external fun setLogLevel(level: Int)
    /** The start token's id; -1 when the engine has none as ids; -2 when the runtime's call
     * failed (lastError() says why). */
    @JvmStatic external fun startToken(handle: Long): Int
    @JvmStatic external fun tokenize(handle: Long, text: ByteArray): IntArray?
    @JvmStatic external fun detokenize(handle: Long, ids: IntArray): ByteArray?
    /** tools: the declarations' JSON array, or null for none. 0 on failure. */
    @JvmStatic external fun conversation(handle: Long, tools: ByteArray?, constrained: Boolean,
                                         maxOutputTokens: Int): Long
    @JvmStatic external fun closeConversation(conversation: Long)
    /** null when the runtime returned none. */
    @JvmStatic external fun render(conversation: Long, message: ByteArray): ByteArray?
    /** The reply message's JSON, or null when the runtime gave none. */
    @JvmStatic external fun send(conversation: Long, message: ByteArray): ByteArray?
    /** null when the runtime gave no benchmark. */
    @JvmStatic external fun benchmark(conversation: Long): String?
}
