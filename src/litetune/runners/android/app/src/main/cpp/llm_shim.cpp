// JNI shim over LiteRT-LM's Engine and Conversation C API (c/engine.h, c/conversation.h) as
// shipped in flutter_edge_ai's native-v0.21.0 libLiteRtLm.so: the generation side of
// litetune's Android device runner, for an LLM bundle `convert --npu` compiled for a Qualcomm
// SoC.
//
// The calls the November 2026 SM8750 measurements made through a hand-made harness
// (MEASUREMENTS.md, "LLMs on a Qualcomm NPU"; the harness is not in this repository): engine,
// conversation, send, benchmark; with the rendering calls litetune's host rendering check
// makes (rendering.py, `runtime_ids`): render_message_to_string, the start token and
// tokenize. Every signature below is the one LiteRT-LM v0.21.0's c/engine.h and
// c/conversation.h declare. Since C API 1.0.0 (c/error_reporter.h, "Return Shape"), first
// released in LiteRT-LM 0.19.0 (version.bzl's C_API_VERSION; 0.21.0's is 1.2.0), every call
// that can fail returns a LiteRtLmStatusCode, 0 for OK, and hands its result through a
// trailing out-parameter; the message of a failure is litert_lm_get_last_error_message() on
// the same thread. Destructors still return void. The runner moved to it from
// native-v0.18.0-h, whose library predates that C API.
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

// LiteRtLmStatusCode crosses the ABI as a non-negative int (c/error_reporter.h).
using Status = int;
constexpr Status kOk = 0;
constexpr int kTokenUnionTypeString = 0;  // kLiteRtLmTokenUnionTypeString
constexpr int kTokenUnionTypeIds = 1;     // kLiteRtLmTokenUnionTypeIds
constexpr int kSamplerTypeTopK = 1;       // kLiteRtLmSamplerTypeTopK
// The C API major version every signature below is written for. A library of another major
// is ABI-incompatible (c/engine.h, litert_lm_get_api_version), and one older than 1.0.0 does
// not export litert_lm_get_api_version at all.
constexpr int kApiMajor = 1;

struct Api {
  void* handle = nullptr;
  // Set only once every symbol below has resolved: a load that failed part-way is retried,
  // not taken for a loaded library.
  bool loaded = false;
  Status (*api_version)(int*, int*, int*);
  const char* (*last_error)();
  Status (*set_min_log_level)(int);
  Status (*settings_create)(const char*, const char*, const char*, const char*, Settings**);
  void (*settings_delete)(Settings*);
  Status (*settings_set_max_num_tokens)(Settings*, int);
  Status (*settings_set_cache_dir)(Settings*, const char*);
  Status (*settings_set_dispatch_lib_dir)(Settings*, const char*);
  Status (*settings_enable_benchmark)(Settings*);
  Status (*engine_create)(const Settings*, Engine**);
  void (*engine_delete)(Engine*);
  Status (*start_token)(Engine*, TokenUnion**);
  Status (*union_type)(const TokenUnion*, int*);
  Status (*union_ids)(const TokenUnion*, const int**, size_t*);
  void (*union_delete)(TokenUnion*);
  Status (*tokenize)(Engine*, const char*, TokenizeResult**);
  void (*tokenize_delete)(TokenizeResult*);
  Status (*tokenize_tokens)(const TokenizeResult*, const int**);
  Status (*tokenize_count)(const TokenizeResult*, size_t*);
  Status (*detokenize)(Engine*, const int*, size_t, DetokenizeResult**);
  void (*detokenize_delete)(DetokenizeResult*);
  Status (*detokenize_string)(const DetokenizeResult*, const char**);
  Status (*session_config_create)(SessionConfig**);
  Status (*session_config_set_sampler)(SessionConfig*, const Sampler*);
  Status (*session_config_set_max_output_tokens)(SessionConfig*, int);
  void (*session_config_delete)(SessionConfig*);
  Status (*sampler_create)(int, Sampler**);
  void (*sampler_delete)(Sampler*);
  Status (*sampler_set_top_k)(Sampler*, int32_t);
  Status (*sampler_set_top_p)(Sampler*, float);
  Status (*sampler_set_temperature)(Sampler*, float);
  Status (*sampler_set_seed)(Sampler*, int32_t);
  Status (*conv_config_create)(ConvConfig**);
  Status (*conv_config_set_session_config)(ConvConfig*, const SessionConfig*);
  Status (*conv_config_set_tools)(ConvConfig*, const char*);
  Status (*conv_config_set_constrained)(ConvConfig*, bool);
  void (*conv_config_delete)(ConvConfig*);
  Status (*conv_create)(Engine*, ConvConfig*, Conv**);
  void (*conv_delete)(Conv*);
  Status (*conv_render)(Conv*, const char*, const char**);
  Status (*optional_args_create)(OptionalArgs**);
  void (*optional_args_delete)(OptionalArgs*);
  Status (*conv_send)(Conv*, const char*, const char*, const OptionalArgs*, JsonResponse**);
  Status (*json_get)(const JsonResponse*, const char**);
  void (*json_delete)(JsonResponse*);
  Status (*conv_benchmark)(Conv*, Benchmark**);
  void (*benchmark_delete)(Benchmark*);
  Status (*bench_num_prefill)(const Benchmark*, size_t*);
  Status (*bench_num_decode)(const Benchmark*, size_t*);
  Status (*bench_prefill_tokens_at)(const Benchmark*, size_t, size_t*);
  Status (*bench_decode_tokens_at)(const Benchmark*, size_t, size_t*);
  Status (*bench_prefill_tps_at)(const Benchmark*, size_t, double*);
  Status (*bench_decode_tps_at)(const Benchmark*, size_t, double*);
  Status (*bench_ttft)(const Benchmark*, double*);
};
Api g;
std::string g_error;

template <typename F>
bool sym(F& f, const char* name) {
  f = reinterpret_cast<F>(dlsym(g.handle, name));
  if (!f) { g_error = std::string("missing symbol ") + name; LOGE("%s", g_error.c_str()); }
  return f != nullptr;
}

// True when `status` is OK; otherwise g_error names the call, the code and the runtime's
// message for it. Only the call and the code are logged: the runtime's message can quote
// the model's own text (a reply its parser rejected), and the host reads this process's
// logcat lines for its NPU evidence and for each prompt's log.
bool ok(Status status, const char* call) {
  if (status == kOk) return true;
  std::string head = std::string(call) + " failed (status " + std::to_string(status) + ")";
  LOGE("%s", head.c_str());
  const char* why = g.last_error ? g.last_error() : nullptr;
  g_error = head + (why && *why ? std::string(": ") + why : std::string());
  return false;
}

// The library's C API version, checked before any other call (c/engine.h).
bool compatible() {
  if (!sym(g.api_version, "litert_lm_get_api_version")) return false;
  int major = -1, minor = -1, patch = -1;
  if (!ok(g.api_version(&major, &minor, &patch), "get_api_version")) return false;
  if (major == kApiMajor) return true;
  g_error = "the library's C API is " + std::to_string(major) + "." + std::to_string(minor) +
            "." + std::to_string(patch) + ", not " + std::to_string(kApiMajor) + ".x";
  LOGE("%s", g_error.c_str());
  return false;
}

bool load(const char* path) {
  if (g.loaded) return true;
  if (!g.handle) g.handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
  if (!g.handle) { g_error = std::string("dlopen: ") + dlerror(); LOGE("%s", g_error.c_str()); return false; }
  g.loaded = compatible() &&
         sym(g.last_error, "litert_lm_get_last_error_message") &&
         sym(g.set_min_log_level, "litert_lm_set_min_log_level") &&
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
  return g.loaded;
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
  if (!ok(g.set_min_log_level(0), "set_min_log_level")) return 0;
  std::string b = str(env, backend);
  std::string cache = str(env, cacheDir);
  std::string dir = str(env, dispatchDir);
  Settings* s = nullptr;
  if (!ok(g.settings_create(str(env, model).c_str(), b.c_str(), nullptr, nullptr, &s),
          "engine_settings_create")) {
    return 0;
  }
  bool set = (maxNumTokens <= 0 ||
              ok(g.settings_set_max_num_tokens(s, maxNumTokens), "engine_settings_set_max_num_tokens")) &&
             ok(g.settings_enable_benchmark(s), "engine_settings_enable_benchmark") &&
             ok(g.settings_set_cache_dir(s, cache.c_str()), "engine_settings_set_cache_dir") &&
             (b != "npu" || ok(g.settings_set_dispatch_lib_dir(s, dir.c_str()),
                               "engine_settings_set_litert_dispatch_lib_dir"));
  if (!set) { g.settings_delete(s); return 0; }
  Engine* e = nullptr;
  Status st = g.engine_create(s, &e);
  g.settings_delete(s);
  if (!ok(st, "engine_create")) return 0;
  return reinterpret_cast<jlong>(new Handle{e});
}

// LiteRT-LM's minimum log severity, as c/engine.h's LiteRtLmLogSeverity numbers it. A refused
// level leaves the one set before and is logged (lastError()).
extern "C" JNIEXPORT void JNICALL
Java_dev_litetune_runner_Llm_setLogLevel(JNIEnv*, jclass, jint level) {
  if (g.set_min_log_level) ok(g.set_min_log_level(level), "set_min_log_level");
}

extern "C" JNIEXPORT void JNICALL
Java_dev_litetune_runner_Llm_destroy(JNIEnv*, jclass, jlong h) {
  auto* hd = reinterpret_cast<Handle*>(h);
  g.engine_delete(hd->engine);
  delete hd;
}

// The start token's id; -1 when the engine has none given as ids, which is a successful call
// that gives no token (c/engine.h: NULL when no start token is configured) or a STRING one
// (engine.py's `bos_token_id` in the 0.18.0 wheel: the first id of an IDS union, else none);
// -2 when a call failed or gave what c/engine.h does not describe, with lastError() naming it.
extern "C" JNIEXPORT jint JNICALL
Java_dev_litetune_runner_Llm_startToken(JNIEnv*, jclass, jlong h) {
  TokenUnion* u = nullptr;
  if (!ok(g.start_token(reinterpret_cast<Handle*>(h)->engine, &u), "engine_get_start_token")) return -2;
  if (!u) return -1;
  int id = -2;
  int type = -1;
  if (ok(g.union_type(u, &type), "token_union_get_type")) {
    if (type == kTokenUnionTypeString) {
      id = -1;
    } else if (type != kTokenUnionTypeIds) {
      g_error = "token_union_get_type gave type " + std::to_string(type);
    } else {
      const int* ids = nullptr;
      size_t n = 0;
      if (ok(g.union_ids(u, &ids, &n), "token_union_get_ids")) {
        if (n == 0 || !ids) g_error = "token_union_get_ids gave no ids";
        else if (ids[0] < 0) g_error = "token_union_get_ids gave a negative id";
        else id = ids[0];
      }
    }
  }
  g.union_delete(u);
  return id;
}

// `text` (UTF-8) through the engine's tokenizer; null on failure.
extern "C" JNIEXPORT jintArray JNICALL
Java_dev_litetune_runner_Llm_tokenize(JNIEnv* env, jclass, jlong h, jbyteArray text) {
  std::string t = fromBytes(env, text);
  TokenizeResult* r = nullptr;
  if (!ok(g.tokenize(reinterpret_cast<Handle*>(h)->engine, t.c_str(), &r), "engine_tokenize")) return nullptr;
  size_t n = 0;
  const int* tokens = nullptr;
  if (!ok(g.tokenize_count(r, &n), "tokenize_result_get_num_tokens") ||
      !ok(g.tokenize_tokens(r, &tokens), "tokenize_result_get_tokens")) {
    g.tokenize_delete(r);
    return nullptr;
  }
  jintArray out = env->NewIntArray(static_cast<jsize>(n));
  if (!out) { g.tokenize_delete(r); return nullptr; }
  // The array may be NULL when the result holds no tokens (c/engine.h).
  if (n > 0 && tokens) {
    env->SetIntArrayRegion(out, 0, static_cast<jsize>(n), reinterpret_cast<const jint*>(tokens));
  }
  g.tokenize_delete(r);
  return out;
}

// The ids' text (UTF-8 bytes); null on failure.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_litetune_runner_Llm_detokenize(JNIEnv* env, jclass, jlong h, jintArray ids) {
  jsize n = env->GetArrayLength(ids);
  std::vector<int> v(static_cast<size_t>(n));
  env->GetIntArrayRegion(ids, 0, n, reinterpret_cast<jint*>(v.data()));
  DetokenizeResult* r = nullptr;
  if (!ok(g.detokenize(reinterpret_cast<Handle*>(h)->engine, v.data(), v.size(), &r), "engine_detokenize")) {
    return nullptr;
  }
  const char* s = nullptr;
  if (!ok(g.detokenize_string(r, &s), "detokenize_result_get_string")) {
    g.detokenize_delete(r);
    return nullptr;
  }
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
  SessionConfig* sc = nullptr;
  if (!ok(g.session_config_create(&sc), "session_config_create")) return 0;
  Sampler* sp = nullptr;
  if (!ok(g.sampler_create(kSamplerTypeTopK, &sp), "sampler_params_create")) {
    g.session_config_delete(sc);
    return 0;
  }
  bool set = ok(g.sampler_set_top_k(sp, 1), "sampler_params_set_top_k") &&
             ok(g.sampler_set_top_p(sp, 1.0f), "sampler_params_set_top_p") &&
             ok(g.sampler_set_temperature(sp, 1.0f), "sampler_params_set_temperature") &&
             ok(g.sampler_set_seed(sp, 0), "sampler_params_set_seed") &&
             ok(g.session_config_set_sampler(sc, sp), "session_config_set_sampler_params");
  g.sampler_delete(sp);
  set = set && (maxOutputTokens <= 0 ||
                ok(g.session_config_set_max_output_tokens(sc, maxOutputTokens),
                   "session_config_set_max_output_tokens"));
  if (!set) { g.session_config_delete(sc); return 0; }
  ConvConfig* cc = nullptr;
  if (!ok(g.conv_config_create(&cc), "conversation_config_create")) {
    g.session_config_delete(sc);
    return 0;
  }
  std::string t = tools ? fromBytes(env, tools) : "";
  set = ok(g.conv_config_set_session_config(cc, sc), "conversation_config_set_session_config") &&
        (t.empty() || ok(g.conv_config_set_tools(cc, t.c_str()), "conversation_config_set_tools")) &&
        (!constrained || ok(g.conv_config_set_constrained(cc, true),
                            "conversation_config_set_enable_constrained_decoding"));
  Conv* c = nullptr;
  bool created = set && ok(g.conv_create(reinterpret_cast<Handle*>(h)->engine, cc, &c),
                           "conversation_create");
  g.conv_config_delete(cc);
  g.session_config_delete(sc);
  if (!created) return 0;
  return reinterpret_cast<jlong>(c);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_litetune_runner_Llm_closeConversation(JNIEnv*, jclass, jlong c) {
  if (c) g.conv_delete(reinterpret_cast<Conv*>(c));
}

// The message JSON rendered through the bundle's template as a first turn, or null when the
// runtime refused it. The string is the conversation's, valid until the next render or until
// the conversation is deleted (the v0.21.0 c/conversation.h comment on
// render_message_to_string), so it is copied at once.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_litetune_runner_Llm_render(JNIEnv* env, jclass, jlong c, jbyteArray message) {
  std::string m = fromBytes(env, message);
  const char* s = nullptr;
  if (!ok(g.conv_render(reinterpret_cast<Conv*>(c), m.c_str(), &s), "render_message_to_string")) {
    return nullptr;
  }
  if (!s) { g_error = "render_message_to_string gave no string"; return nullptr; }
  return bytes(env, s);
}

// Blocking send: the runtime's JSON of the reply message (UTF-8), or null when it gave no
// reply (lastError() carries the runtime's message; the rest is in the log). A successful
// call that hands back no string is no reply either: c/conversation.h sets the string on
// success, so a NULL one is not an empty reply.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_litetune_runner_Llm_send(JNIEnv* env, jclass, jlong c, jbyteArray message) {
  std::string m = fromBytes(env, message);
  OptionalArgs* oa = nullptr;
  if (!ok(g.optional_args_create(&oa), "conversation_optional_args_create")) return nullptr;
  JsonResponse* r = nullptr;
  Status st = g.conv_send(reinterpret_cast<Conv*>(c), m.c_str(), nullptr, oa, &r);
  g.optional_args_delete(oa);
  if (!ok(st, "send_message")) return nullptr;
  const char* s = nullptr;
  if (!ok(g.json_get(r, &s), "json_response_get_string")) {
    g.json_delete(r);
    return nullptr;
  }
  if (!s) {
    g_error = "json_response_get_string gave no string";
    LOGE("%s", g_error.c_str());
    g.json_delete(r);
    return nullptr;
  }
  jbyteArray out = bytes(env, s);
  g.json_delete(r);
  return out;
}

namespace {
// A JSON number, or null for a value JSON cannot hold (a rate over a zero duration).
std::string num(double v) { return std::isfinite(v) ? std::to_string(v) : "null"; }
}  // namespace

// The conversation's benchmark counters: {ttft_s, prefill: [{tokens, tps}], decode: [...]},
// or null when the runtime gave none or a counter failed (lastError() says which).
extern "C" JNIEXPORT jstring JNICALL
Java_dev_litetune_runner_Llm_benchmark(JNIEnv* env, jclass, jlong c) {
  Benchmark* bi = nullptr;
  if (!ok(g.conv_benchmark(reinterpret_cast<Conv*>(c), &bi), "conversation_get_benchmark_info")) {
    return nullptr;
  }
  size_t np = 0, nd = 0;
  double ttft = 0;
  bool good = ok(g.bench_num_prefill(bi, &np), "benchmark_info_get_num_prefill_turns") &&
              ok(g.bench_num_decode(bi, &nd), "benchmark_info_get_num_decode_turns") &&
              ok(g.bench_ttft(bi, &ttft), "benchmark_info_get_time_to_first_token");
  std::string j = "{\"ttft_s\":" + num(ttft) + ",\"prefill\":[";
  for (size_t i = 0; good && i < np; ++i) {
    size_t tokens = 0;
    double tps = 0;
    good = ok(g.bench_prefill_tokens_at(bi, i, &tokens), "benchmark_info_get_prefill_token_count_at") &&
           ok(g.bench_prefill_tps_at(bi, i, &tps), "benchmark_info_get_prefill_tokens_per_sec_at");
    if (i) j += ",";
    j += "{\"tokens\":" + std::to_string(tokens) + ",\"tps\":" + num(tps) + "}";
  }
  j += "],\"decode\":[";
  for (size_t i = 0; good && i < nd; ++i) {
    size_t tokens = 0;
    double tps = 0;
    good = ok(g.bench_decode_tokens_at(bi, i, &tokens), "benchmark_info_get_decode_token_count_at") &&
           ok(g.bench_decode_tps_at(bi, i, &tps), "benchmark_info_get_decode_tokens_per_sec_at");
    if (i) j += ",";
    j += "{\"tokens\":" + std::to_string(tokens) + ",\"tps\":" + num(tps) + "}";
  }
  j += "]}";
  g.benchmark_delete(bi);
  if (!good) return nullptr;
  return env->NewStringUTF(j.c_str());
}
