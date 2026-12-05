// JNI shim over LiteRT-LM's Engine and Conversation C API (c/engine.h) as shipped in
// flutter_edge_ai's native-v0.18.0-h libLiteRtLm.so: the generation side of litetune's
// Android device runner, for an LLM bundle `convert --npu` compiled for a Qualcomm SoC.
//
// The calls the November 2026 SM8750 measurements made through a hand-made harness
// (MEASUREMENTS.md, "LLMs on a Qualcomm NPU"; the harness is not in this repository): engine,
// conversation, send, benchmark; with the rendering calls litetune's host rendering check
// makes (rendering.py, `runtime_ids`): render_message_to_string, the start token and
// tokenize. Every signature below is the one the litert-lm 0.18.0 Python wheel declares for
// the same C API (litert_lm/_ffi.py).
#include <dlfcn.h>
#include <jni.h>
#include <android/log.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#define TAG "litetune-runner"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {
struct Settings; struct Engine; struct SessionConfig; struct ConvConfig; struct Conv;
struct OptionalArgs; struct JsonResponse; struct Benchmark; struct Sampler;
struct TokenizeResult; struct DetokenizeResult; struct TokenUnion;

struct Api {
  void* handle = nullptr;
  void (*set_min_log_level)(int);
  Settings* (*settings_create)(const char*, const char*, const char*, const char*);
  void (*settings_delete)(Settings*);
  void (*settings_set_max_num_tokens)(Settings*, int);
  void (*settings_set_cache_dir)(Settings*, const char*);
  void (*settings_set_dispatch_lib_dir)(Settings*, const char*);
  void (*settings_enable_benchmark)(Settings*);
  Engine* (*engine_create)(const Settings*);
  void (*engine_delete)(Engine*);
  TokenUnion* (*start_token)(Engine*);
  int (*union_type)(const TokenUnion*);
  int (*union_ids)(const TokenUnion*, int**, size_t*);
  void (*union_delete)(TokenUnion*);
  TokenizeResult* (*tokenize)(Engine*, const char*);
  void (*tokenize_delete)(TokenizeResult*);
  const int* (*tokenize_tokens)(const TokenizeResult*);
  size_t (*tokenize_count)(const TokenizeResult*);
  DetokenizeResult* (*detokenize)(Engine*, const int*, size_t);
  void (*detokenize_delete)(DetokenizeResult*);
  const char* (*detokenize_string)(const DetokenizeResult*);
  SessionConfig* (*session_config_create)();
  void (*session_config_set_sampler)(SessionConfig*, const Sampler*);
  void (*session_config_set_max_output_tokens)(SessionConfig*, int);
  void (*session_config_delete)(SessionConfig*);
  Sampler* (*sampler_create)(int);
  void (*sampler_delete)(Sampler*);
  void (*sampler_set_top_k)(Sampler*, int);
  void (*sampler_set_top_p)(Sampler*, float);
  void (*sampler_set_temperature)(Sampler*, float);
  void (*sampler_set_seed)(Sampler*, int);
  ConvConfig* (*conv_config_create)();
  void (*conv_config_set_session_config)(ConvConfig*, const SessionConfig*);
  void (*conv_config_set_tools)(ConvConfig*, const char*);
  void (*conv_config_set_constrained)(ConvConfig*, bool);
  void (*conv_config_delete)(ConvConfig*);
  Conv* (*conv_create)(Engine*, ConvConfig*);
  void (*conv_delete)(Conv*);
  const char* (*conv_render)(Conv*, const char*);
  OptionalArgs* (*optional_args_create)();
  void (*optional_args_delete)(OptionalArgs*);
  JsonResponse* (*conv_send)(Conv*, const char*, const char*, const OptionalArgs*);
  const char* (*json_get)(const JsonResponse*);
  void (*json_delete)(JsonResponse*);
  Benchmark* (*conv_benchmark)(Conv*);
  void (*benchmark_delete)(Benchmark*);
  int (*bench_num_prefill)(const Benchmark*);
  int (*bench_num_decode)(const Benchmark*);
  int (*bench_prefill_tokens_at)(const Benchmark*, int);
  int (*bench_decode_tokens_at)(const Benchmark*, int);
  double (*bench_prefill_tps_at)(const Benchmark*, int);
  double (*bench_decode_tps_at)(const Benchmark*, int);
  double (*bench_ttft)(const Benchmark*);
};
Api g;
std::string g_error;

template <typename F>
bool sym(F& f, const char* name) {
  f = reinterpret_cast<F>(dlsym(g.handle, name));
  if (!f) { g_error = std::string("missing symbol ") + name; LOGE("%s", g_error.c_str()); }
  return f != nullptr;
}

bool load(const char* path) {
  if (g.handle) return true;
  g.handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
  if (!g.handle) { g_error = std::string("dlopen: ") + dlerror(); LOGE("%s", g_error.c_str()); return false; }
  return sym(g.set_min_log_level, "litert_lm_set_min_log_level") &&
         sym(g.settings_create, "litert_lm_engine_settings_create") &&
         sym(g.settings_delete, "litert_lm_engine_settings_delete") &&
         sym(g.settings_set_max_num_tokens, "litert_lm_engine_settings_set_max_num_tokens") &&
         sym(g.settings_set_cache_dir, "litert_lm_engine_settings_set_cache_dir") &&
         sym(g.settings_set_dispatch_lib_dir, "litert_lm_engine_settings_set_litert_dispatch_lib_dir") &&
         sym(g.settings_enable_benchmark, "litert_lm_engine_settings_enable_benchmark") &&
         sym(g.engine_create, "litert_lm_engine_create") &&
         sym(g.engine_delete, "litert_lm_engine_delete") &&
         sym(g.start_token, "litert_lm_engine_get_start_token") &&
         sym(g.union_type, "litert_lm_token_union_get_type") &&
         sym(g.union_ids, "litert_lm_token_union_get_ids") &&
         sym(g.union_delete, "litert_lm_token_union_delete") &&
         sym(g.tokenize, "litert_lm_engine_tokenize") &&
         sym(g.tokenize_delete, "litert_lm_tokenize_result_delete") &&
         sym(g.tokenize_tokens, "litert_lm_tokenize_result_get_tokens") &&
         sym(g.tokenize_count, "litert_lm_tokenize_result_get_num_tokens") &&
         sym(g.detokenize, "litert_lm_engine_detokenize") &&
         sym(g.detokenize_delete, "litert_lm_detokenize_result_delete") &&
         sym(g.detokenize_string, "litert_lm_detokenize_result_get_string") &&
         sym(g.session_config_create, "litert_lm_session_config_create") &&
         sym(g.session_config_set_sampler, "litert_lm_session_config_set_sampler_params") &&
         sym(g.session_config_set_max_output_tokens, "litert_lm_session_config_set_max_output_tokens") &&
         sym(g.session_config_delete, "litert_lm_session_config_delete") &&
         sym(g.sampler_create, "litert_lm_sampler_params_create") &&
         sym(g.sampler_delete, "litert_lm_sampler_params_delete") &&
         sym(g.sampler_set_top_k, "litert_lm_sampler_params_set_top_k") &&
         sym(g.sampler_set_top_p, "litert_lm_sampler_params_set_top_p") &&
         sym(g.sampler_set_temperature, "litert_lm_sampler_params_set_temperature") &&
         sym(g.sampler_set_seed, "litert_lm_sampler_params_set_seed") &&
         sym(g.conv_config_create, "litert_lm_conversation_config_create") &&
         sym(g.conv_config_set_session_config, "litert_lm_conversation_config_set_session_config") &&
         sym(g.conv_config_set_tools, "litert_lm_conversation_config_set_tools") &&
         sym(g.conv_config_set_constrained, "litert_lm_conversation_config_set_enable_constrained_decoding") &&
         sym(g.conv_config_delete, "litert_lm_conversation_config_delete") &&
         sym(g.conv_create, "litert_lm_conversation_create") &&
         sym(g.conv_delete, "litert_lm_conversation_delete") &&
         sym(g.conv_render, "litert_lm_conversation_render_message_to_string") &&
         sym(g.optional_args_create, "litert_lm_conversation_optional_args_create") &&
         sym(g.optional_args_delete, "litert_lm_conversation_optional_args_delete") &&
         sym(g.conv_send, "litert_lm_conversation_send_message") &&
         sym(g.json_get, "litert_lm_json_response_get_string") &&
         sym(g.json_delete, "litert_lm_json_response_delete") &&
         sym(g.conv_benchmark, "litert_lm_conversation_get_benchmark_info") &&
         sym(g.benchmark_delete, "litert_lm_benchmark_info_delete") &&
         sym(g.bench_num_prefill, "litert_lm_benchmark_info_get_num_prefill_turns") &&
         sym(g.bench_num_decode, "litert_lm_benchmark_info_get_num_decode_turns") &&
         sym(g.bench_prefill_tokens_at, "litert_lm_benchmark_info_get_prefill_token_count_at") &&
         sym(g.bench_decode_tokens_at, "litert_lm_benchmark_info_get_decode_token_count_at") &&
         sym(g.bench_prefill_tps_at, "litert_lm_benchmark_info_get_prefill_tokens_per_sec_at") &&
         sym(g.bench_decode_tps_at, "litert_lm_benchmark_info_get_decode_tokens_per_sec_at") &&
         sym(g.bench_ttft, "litert_lm_benchmark_info_get_time_to_first_token");
}

std::string str(JNIEnv* env, jstring s) {
  if (s == nullptr) return "";
  const char* c = env->GetStringUTFChars(s, nullptr);
  std::string out(c ? c : "");
  if (c) env->ReleaseStringUTFChars(s, c);
  return out;
}

// Java strings carry modified UTF-8; a model's reply or a rendering may hold any code point,
// so text crosses as bytes.
jbyteArray bytes(JNIEnv* env, const std::string& s) {
  jbyteArray out = env->NewByteArray(static_cast<jsize>(s.size()));
  if (!out) return nullptr;  // an OutOfMemoryError is pending in Java
  env->SetByteArrayRegion(out, 0, static_cast<jsize>(s.size()),
                          reinterpret_cast<const jbyte*>(s.data()));
  return out;
}

std::string fromBytes(JNIEnv* env, jbyteArray b) {
  jsize n = env->GetArrayLength(b);
  std::string out(static_cast<size_t>(n), '\0');
  env->GetByteArrayRegion(b, 0, n, reinterpret_cast<jbyte*>(out.data()));
  return out;
}

struct Handle { Engine* engine; };
}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_dev_litetune_runner_Llm_lastError(JNIEnv* env, jclass) { return env->NewStringUTF(g_error.c_str()); }

// An Engine on `backend` ("npu" here) with the benchmark on, the dispatch library taken from
// `dispatchDir`, and `maxNumTokens` as the bundle's cache length. 0 on failure (lastError()).
extern "C" JNIEXPORT jlong JNICALL
Java_dev_litetune_runner_Llm_create(JNIEnv* env, jclass, jstring lib, jstring model, jstring backend,
                                    jstring dispatchDir, jstring cacheDir, jint maxNumTokens) {
  if (!load(str(env, lib).c_str())) return 0;
  g.set_min_log_level(0);
  std::string b = str(env, backend);
  Settings* s = g.settings_create(str(env, model).c_str(), b.c_str(), nullptr, nullptr);
  if (!s) { g_error = "engine_settings_create returned NULL"; return 0; }
  if (maxNumTokens > 0) g.settings_set_max_num_tokens(s, maxNumTokens);
  g.settings_enable_benchmark(s);
  g.settings_set_cache_dir(s, str(env, cacheDir).c_str());
  if (b == "npu") g.settings_set_dispatch_lib_dir(s, str(env, dispatchDir).c_str());
  Engine* e = g.engine_create(s);
  g.settings_delete(s);
  if (!e) { g_error = "engine_create returned NULL"; return 0; }
  return reinterpret_cast<jlong>(new Handle{e});
}

// LiteRT-LM's minimum log severity, as litert_lm/_ffi.py's LogSeverity numbers it.
extern "C" JNIEXPORT void JNICALL
Java_dev_litetune_runner_Llm_setLogLevel(JNIEnv*, jclass, jint level) {
  if (g.set_min_log_level) g.set_min_log_level(level);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_litetune_runner_Llm_destroy(JNIEnv*, jclass, jlong h) {
  auto* hd = reinterpret_cast<Handle*>(h);
  g.engine_delete(hd->engine);
  delete hd;
}

// The start token's id, or -1 when the model has none given as ids (engine.py's
// `bos_token_id` in the 0.18.0 wheel: the first id of an IDS union, else none).
extern "C" JNIEXPORT jint JNICALL
Java_dev_litetune_runner_Llm_startToken(JNIEnv*, jclass, jlong h) {
  TokenUnion* u = g.start_token(reinterpret_cast<Handle*>(h)->engine);
  if (!u) return -1;
  int id = -1;
  if (g.union_type(u) == 1) {  // TokenUnionType.IDS
    int* ids = nullptr;
    size_t n = 0;
    if (g.union_ids(u, &ids, &n) == 0 && n > 0) id = ids[0];
    else g_error = "token_union_get_ids failed on the start token";
  }
  g.union_delete(u);
  return id;
}

// `text` (UTF-8) through the engine's tokenizer; null on failure.
extern "C" JNIEXPORT jintArray JNICALL
Java_dev_litetune_runner_Llm_tokenize(JNIEnv* env, jclass, jlong h, jbyteArray text) {
  std::string t = fromBytes(env, text);
  TokenizeResult* r = g.tokenize(reinterpret_cast<Handle*>(h)->engine, t.c_str());
  if (!r) { g_error = "tokenize returned NULL"; return nullptr; }
  size_t n = g.tokenize_count(r);
  jintArray out = env->NewIntArray(static_cast<jsize>(n));
  if (!out) { g.tokenize_delete(r); return nullptr; }
  env->SetIntArrayRegion(out, 0, static_cast<jsize>(n), reinterpret_cast<const jint*>(g.tokenize_tokens(r)));
  g.tokenize_delete(r);
  return out;
}

// The ids' text (UTF-8 bytes); null on failure.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_litetune_runner_Llm_detokenize(JNIEnv* env, jclass, jlong h, jintArray ids) {
  jsize n = env->GetArrayLength(ids);
  std::vector<int> v(static_cast<size_t>(n));
  env->GetIntArrayRegion(ids, 0, n, reinterpret_cast<jint*>(v.data()));
  DetokenizeResult* r = g.detokenize(reinterpret_cast<Handle*>(h)->engine, v.data(), v.size());
  if (!r) { g_error = "detokenize returned NULL"; return nullptr; }
  const char* s = g.detokenize_string(r);
  jbyteArray out = bytes(env, s ? s : "");
  g.detokenize_delete(r);
  return out;
}

// A conversation with top_k 1 sampling, `maxOutputTokens`, and the declarations JSON
// (`tools`, empty for none) with constrained decoding as asked. The sampler type is TOP_K
// (1), the one the SM8750 measurements gave their NPU runs. 0 on failure.
extern "C" JNIEXPORT jlong JNICALL
Java_dev_litetune_runner_Llm_conversation(JNIEnv* env, jclass, jlong h, jbyteArray tools,
                                          jboolean constrained, jint maxOutputTokens) {
  SessionConfig* sc = g.session_config_create();
  if (!sc) { g_error = "session_config_create returned NULL"; return 0; }
  Sampler* sp = g.sampler_create(1);
  if (!sp) { g.session_config_delete(sc); g_error = "sampler_params_create returned NULL"; return 0; }
  g.sampler_set_top_k(sp, 1);
  g.sampler_set_top_p(sp, 1.0f);
  g.sampler_set_temperature(sp, 1.0f);
  g.sampler_set_seed(sp, 0);
  g.session_config_set_sampler(sc, sp);
  g.sampler_delete(sp);
  if (maxOutputTokens > 0) g.session_config_set_max_output_tokens(sc, maxOutputTokens);
  ConvConfig* cc = g.conv_config_create();
  if (!cc) { g.session_config_delete(sc); g_error = "conversation_config_create returned NULL"; return 0; }
  g.conv_config_set_session_config(cc, sc);
  std::string t = tools ? fromBytes(env, tools) : "";
  if (!t.empty()) g.conv_config_set_tools(cc, t.c_str());
  if (constrained) g.conv_config_set_constrained(cc, true);
  Conv* c = g.conv_create(reinterpret_cast<Handle*>(h)->engine, cc);
  g.conv_config_delete(cc);
  g.session_config_delete(sc);
  if (!c) { g_error = "conversation_create returned NULL"; return 0; }
  return reinterpret_cast<jlong>(c);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_litetune_runner_Llm_closeConversation(JNIEnv*, jclass, jlong c) {
  if (c) g.conv_delete(reinterpret_cast<Conv*>(c));
}

// The message JSON rendered through the bundle's template as a first turn, or null when the
// runtime returned NULL. The string is the conversation's, valid until the next render (the
// v0.18.0 c/engine.h comment on render_message_to_string), so it is copied at once.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_litetune_runner_Llm_render(JNIEnv* env, jclass, jlong c, jbyteArray message) {
  std::string m = fromBytes(env, message);
  const char* s = g.conv_render(reinterpret_cast<Conv*>(c), m.c_str());
  if (!s) { g_error = "render_message_to_string returned NULL"; return nullptr; }
  return bytes(env, s);
}

// Blocking send: the runtime's JSON of the reply message (UTF-8), or null when it gave no
// reply (its reason is in the log).
extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_litetune_runner_Llm_send(JNIEnv* env, jclass, jlong c, jbyteArray message) {
  std::string m = fromBytes(env, message);
  OptionalArgs* oa = g.optional_args_create();
  JsonResponse* r = g.conv_send(reinterpret_cast<Conv*>(c), m.c_str(), nullptr, oa);
  if (oa) g.optional_args_delete(oa);
  if (!r) { g_error = "send_message returned NULL"; return nullptr; }
  const char* s = g.json_get(r);
  jbyteArray out = bytes(env, s ? s : "");
  g.json_delete(r);
  return out;
}

namespace {
// A JSON number, or null for a value JSON cannot hold (a rate over a zero duration).
std::string num(double v) { return std::isfinite(v) ? std::to_string(v) : "null"; }
}  // namespace

// The conversation's benchmark counters: {ttft_s, prefill: [{tokens, tps}], decode: [...]},
// or null when the runtime gave none (lastError() says so).
extern "C" JNIEXPORT jstring JNICALL
Java_dev_litetune_runner_Llm_benchmark(JNIEnv* env, jclass, jlong c) {
  Benchmark* bi = g.conv_benchmark(reinterpret_cast<Conv*>(c));
  if (!bi) { g_error = "conversation_get_benchmark_info returned NULL"; return nullptr; }
  int np = g.bench_num_prefill(bi), nd = g.bench_num_decode(bi);
  std::string j = "{\"ttft_s\":" + num(g.bench_ttft(bi)) + ",\"prefill\":[";
  for (int i = 0; i < np; ++i) {
    if (i) j += ",";
    j += "{\"tokens\":" + std::to_string(g.bench_prefill_tokens_at(bi, i)) +
         ",\"tps\":" + num(g.bench_prefill_tps_at(bi, i)) + "}";
  }
  j += "],\"decode\":[";
  for (int i = 0; i < nd; ++i) {
    if (i) j += ",";
    j += "{\"tokens\":" + std::to_string(g.bench_decode_tokens_at(bi, i)) +
         ",\"tps\":" + num(g.bench_decode_tps_at(bi, i)) + "}";
  }
  j += "]}";
  g.benchmark_delete(bi);
  return env->NewStringUTF(j.c_str());
}
