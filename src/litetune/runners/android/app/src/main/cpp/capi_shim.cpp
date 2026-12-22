// JNI shim over LiteRT-LM's EmbeddingEngine C API (c/embedding_engine.h, c/engine.h) as
// shipped in flutter_edge_ai's native-v0.21.0 libLiteRtLm.so. Ported from the hand-made
// harnesses of the Qualcomm NPU measurements (measurements/2026-10-31-eg2-npu-aot/harness and
// 2026-11-04-eg2-image-npu/harness, capi_shim.cpp): the same calls and settings, the GPU path
// left out. Since C API 1.0.0 (c/error_reporter.h, "Return Shape"), first released in LiteRT-LM
// 0.19.0 (version.bzl's C_API_VERSION; 0.21.0's is 1.2.0), every call that can fail returns a
// LiteRtLmStatusCode, 0 for OK, and hands its result through a trailing out-parameter; the
// message of a failure is litert_lm_get_last_error_message() on the same thread. Destructors
// still return void. The runner moved to it from native-v0.18.0-h, whose library predates
// that C API.
#include <dlfcn.h>
#include <jni.h>
#include <android/log.h>

#include <cstdint>
#include <cstring>
#include <string>

#define TAG "litetune-runner"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {
struct Settings; struct Engine; struct Options; struct Response; struct InputData;

// LiteRtLmStatusCode crosses the ABI as a non-negative int (c/error_reporter.h).
using Status = int;
constexpr Status kOk = 0;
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
  Status (*settings_set_num_threads)(Settings*, int);
  Status (*settings_set_cache_dir)(Settings*, const char*);
  Status (*settings_set_dispatch_lib_dir)(Settings*, const char*);
  Status (*settings_set_vision_dispatch_lib_dir)(Settings*, const char*);
  Status (*settings_set_vision_tokens_per_image)(Settings*, int);
  Status (*settings_set_max_input_length)(Settings*, int);
  Status (*engine_create)(const Settings*, Engine**);
  void (*engine_delete)(Engine*);
  Status (*options_create)(Options**);
  void (*options_delete)(Options*);
  Status (*options_set_normalize)(Options*, bool);
  Status (*options_set_insert_special_tokens)(Options*, bool);
  Status (*options_set_input_overflow_strategy)(Options*, int);
  Status (*input_create)(int, const void*, size_t, InputData**);
  void (*input_delete)(InputData*);
  Status (*compute)(Engine*, const InputData* const*, size_t, const Options*, Response**);
  void (*response_delete)(Response*);
  Status (*response_size)(const Response*, size_t*);
  Status (*response_values)(const Response*, const float**);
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
// message for it. Only the call and the code are logged, as llm_shim.cpp does: the host
// reads this process's logcat lines for its NPU evidence.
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
         sym(g.settings_create, "litert_lm_embedding_engine_settings_create") &&
         sym(g.settings_delete, "litert_lm_embedding_engine_settings_delete") &&
         sym(g.settings_set_num_threads, "litert_lm_embedding_engine_settings_set_num_threads") &&
         sym(g.settings_set_cache_dir, "litert_lm_embedding_engine_settings_set_cache_dir") &&
         sym(g.settings_set_dispatch_lib_dir, "litert_lm_embedding_engine_settings_set_litert_dispatch_lib_dir") &&
         sym(g.settings_set_vision_dispatch_lib_dir, "litert_lm_embedding_engine_settings_set_vision_litert_dispatch_lib_dir") &&
         sym(g.settings_set_vision_tokens_per_image, "litert_lm_embedding_engine_settings_set_vision_tokens_per_image") &&
         sym(g.settings_set_max_input_length, "litert_lm_embedding_engine_settings_set_max_input_length") &&
         sym(g.engine_create, "litert_lm_embedding_engine_create") &&
         sym(g.engine_delete, "litert_lm_embedding_engine_delete") &&
         sym(g.options_create, "litert_lm_embedding_options_create") &&
         sym(g.options_delete, "litert_lm_embedding_options_delete") &&
         sym(g.options_set_normalize, "litert_lm_embedding_options_set_normalize") &&
         sym(g.options_set_insert_special_tokens, "litert_lm_embedding_options_set_insert_special_tokens") &&
         sym(g.options_set_input_overflow_strategy, "litert_lm_embedding_options_set_input_overflow_strategy") &&
         sym(g.input_create, "litert_lm_input_data_create") &&
         sym(g.input_delete, "litert_lm_input_data_delete") &&
         sym(g.compute, "litert_lm_embedding_engine_compute_embedding") &&
         sym(g.response_delete, "litert_lm_embedding_response_delete") &&
         sym(g.response_size, "litert_lm_embedding_response_get_size") &&
         sym(g.response_values, "litert_lm_embedding_response_get_values");
  return g.loaded;
}

struct Handle { Engine* engine; Options* options; };
std::string str(JNIEnv* env, jstring s) {
  const char* c = env->GetStringUTFChars(s, nullptr);
  std::string out(c);
  env->ReleaseStringUTFChars(s, c);
  return out;
}

// One input of `type` (0 = text, 1 = image: kLiteRtLmInputDataType* in c/engine.h), embedded
// with the handle's options. null on failure (lastError()).
jfloatArray embedOne(JNIEnv* env, Handle* hd, int type, const void* data, size_t size) {
  InputData* in = nullptr;
  if (!ok(g.input_create(type, data, size, &in), "input_data_create")) return nullptr;
  const InputData* ins[1] = {in};
  Response* r = nullptr;
  Status st = g.compute(hd->engine, ins, 1, hd->options, &r);
  g.input_delete(in);
  if (!ok(st, "compute_embedding")) return nullptr;
  size_t n = 0;
  const float* values = nullptr;
  if (!ok(g.response_size(r, &n), "embedding_response_get_size") ||
      !ok(g.response_values(r, &values), "embedding_response_get_values")) {
    g.response_delete(r);
    return nullptr;
  }
  // A successful response with no values is not an embedding: refused by name rather than
  // handed back as an empty vector.
  if (n == 0 || values == nullptr) {
    g_error = n == 0 ? "embedding_response_get_size gave 0 values"
                     : "embedding_response_get_values gave no array";
    LOGE("%s", g_error.c_str());
    g.response_delete(r);
    return nullptr;
  }
  jfloatArray out = env->NewFloatArray(static_cast<jsize>(n));
  if (out) env->SetFloatArrayRegion(out, 0, static_cast<jsize>(n), values);
  g.response_delete(r);
  return out;
}
}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_dev_litetune_runner_Capi_lastError(JNIEnv* env, jclass) { return env->NewStringUTF(g_error.c_str()); }

// backend / visionBackend: "cpu" | "npu"; visionBackend "" = no vision executor (a text file).
// Returns a handle, or 0 (lastError() says why).
extern "C" JNIEXPORT jlong JNICALL
Java_dev_litetune_runner_Capi_create(JNIEnv* env, jclass, jstring lib, jstring model, jstring backend,
                                     jstring visionBackend, jstring dispatchDir, jstring cacheDir,
                                     jint threads, jint maxLen, jint visionTokens) {
  if (!load(str(env, lib).c_str())) return 0;
  if (!ok(g.set_min_log_level(0), "set_min_log_level")) return 0;
  std::string b = str(env, backend);
  std::string vb = str(env, visionBackend);
  std::string dir = str(env, dispatchDir);
  std::string cache = str(env, cacheDir);
  Settings* s = nullptr;
  if (!ok(g.settings_create(str(env, model).c_str(), b.c_str(),
                            vb.empty() ? nullptr : vb.c_str(), nullptr, &s),
          "embedding_engine_settings_create")) {
    return 0;
  }
  // LiteRT-LM 0.18.0 took the dispatch directory from the main executor settings whenever
  // any tower was on the NPU (the image harness's note), so it is set for either; the vision
  // settings get it too when the vision tower is on the NPU.
  bool set =
      (threads <= 0 || ok(g.settings_set_num_threads(s, threads), "settings_set_num_threads")) &&
      ok(g.settings_set_cache_dir(s, cache.c_str()), "settings_set_cache_dir") &&
      (!(b == "npu" || vb == "npu") ||
       ok(g.settings_set_dispatch_lib_dir(s, dir.c_str()), "settings_set_litert_dispatch_lib_dir")) &&
      (vb != "npu" || ok(g.settings_set_vision_dispatch_lib_dir(s, dir.c_str()),
                         "settings_set_vision_litert_dispatch_lib_dir")) &&
      (vb.empty() || visionTokens <= 0 ||
       ok(g.settings_set_vision_tokens_per_image(s, visionTokens),
          "settings_set_vision_tokens_per_image")) &&
      ok(g.settings_set_max_input_length(s, maxLen), "settings_set_max_input_length");
  if (!set) { g.settings_delete(s); return 0; }
  Engine* e = nullptr;
  Status st = g.engine_create(s, &e);
  g.settings_delete(s);
  if (!ok(st, "embedding_engine_create")) return 0;
  Options* o = nullptr;
  bool opts = ok(g.options_create(&o), "embedding_options_create") &&
              ok(g.options_set_normalize(o, true), "embedding_options_set_normalize") &&
              ok(g.options_set_insert_special_tokens(o, true), "embedding_options_set_insert_special_tokens") &&
              ok(g.options_set_input_overflow_strategy(o, 2),  // kLiteRtLmInputOverflowStrategyError
                 "embedding_options_set_input_overflow_strategy");
  if (!opts) {
    g.options_delete(o);  // NULL-safe (c/error_reporter.h: the *_delete destructors)
    g.engine_delete(e);
    return 0;
  }
  return reinterpret_cast<jlong>(new Handle{e, o});
}

// The embedding of `text` (the decider's prefix and the text, UTF-8).
extern "C" JNIEXPORT jfloatArray JNICALL
Java_dev_litetune_runner_Capi_embed(JNIEnv* env, jclass, jlong h, jbyteArray bytes) {
  jsize n = env->GetArrayLength(bytes);
  jbyte* p = env->GetByteArrayElements(bytes, nullptr);
  jfloatArray out = embedOne(env, reinterpret_cast<Handle*>(h), 0, p, static_cast<size_t>(n));
  env->ReleaseByteArrayElements(bytes, p, JNI_ABORT);
  return out;
}

// The embedding of one picture given as its encoded file bytes (JPEG/PNG).
extern "C" JNIEXPORT jfloatArray JNICALL
Java_dev_litetune_runner_Capi_embedImage(JNIEnv* env, jclass, jlong h, jbyteArray bytes) {
  jsize n = env->GetArrayLength(bytes);
  jbyte* p = env->GetByteArrayElements(bytes, nullptr);
  jfloatArray out = embedOne(env, reinterpret_cast<Handle*>(h), 1, p, static_cast<size_t>(n));
  env->ReleaseByteArrayElements(bytes, p, JNI_ABORT);
  return out;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_litetune_runner_Capi_destroy(JNIEnv*, jclass, jlong h) {
  auto* hd = reinterpret_cast<Handle*>(h);
  g.options_delete(hd->options);
  g.engine_delete(hd->engine);
  delete hd;
}
