// JNI shim over LiteRT-LM's EmbeddingEngine C API (c/embedding_engine.h, c/engine.h) as
// shipped in flutter_edge_ai's native-v0.18.0-h libLiteRtLm.so. Ported from the hand-made
// harnesses of the Qualcomm NPU measurements (measurements/2026-10-31-eg2-npu-aot/harness and
// 2026-11-04-eg2-image-npu/harness, capi_shim.cpp): the same calls and settings, the GPU path
// left out. litetune's Windows runner (litetune.device_runner.RUNNER_SCRIPT) makes the same
// calls over ctypes.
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

struct Api {
  void* handle = nullptr;
  void (*set_min_log_level)(int);
  Settings* (*settings_create)(const char*, const char*, const char*, const char*);
  void (*settings_delete)(Settings*);
  void (*settings_set_num_threads)(Settings*, int);
  void (*settings_set_cache_dir)(Settings*, const char*);
  void (*settings_set_dispatch_lib_dir)(Settings*, const char*);
  void (*settings_set_vision_dispatch_lib_dir)(Settings*, const char*);
  void (*settings_set_vision_tokens_per_image)(Settings*, int);
  void (*settings_set_max_input_length)(Settings*, int);
  Engine* (*engine_create)(const Settings*);
  void (*engine_delete)(Engine*);
  Options* (*options_create)();
  void (*options_delete)(Options*);
  void (*options_set_normalize)(Options*, bool);
  void (*options_set_insert_special_tokens)(Options*, bool);
  void (*options_set_input_overflow_strategy)(Options*, int);
  InputData* (*input_create)(int, const void*, size_t);
  void (*input_delete)(InputData*);
  Response* (*compute)(Engine*, const InputData* const*, size_t, const Options*);
  void (*response_delete)(Response*);
  size_t (*response_size)(const Response*);
  const float* (*response_values)(const Response*);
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
}

struct Handle { Engine* engine; Options* options; };
std::string str(JNIEnv* env, jstring s) {
  const char* c = env->GetStringUTFChars(s, nullptr);
  std::string out(c);
  env->ReleaseStringUTFChars(s, c);
  return out;
}

// One input of `type` (0 = text, 1 = image: the enum order in c/engine.h), embedded with the
// handle's options. null on failure (lastError()).
jfloatArray embedOne(JNIEnv* env, Handle* hd, int type, const void* data, size_t size) {
  InputData* in = g.input_create(type, data, size);
  if (!in) { g_error = "input_data_create returned NULL"; return nullptr; }
  const InputData* ins[1] = {in};
  Response* r = g.compute(hd->engine, ins, 1, hd->options);
  g.input_delete(in);
  if (!r) { g_error = "compute_embedding returned NULL"; return nullptr; }
  size_t n = g.response_size(r);
  jfloatArray out = env->NewFloatArray(static_cast<jsize>(n));
  env->SetFloatArrayRegion(out, 0, static_cast<jsize>(n), g.response_values(r));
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
  g.set_min_log_level(0);
  std::string b = str(env, backend);
  std::string vb = str(env, visionBackend);
  std::string dir = str(env, dispatchDir);
  Settings* s = g.settings_create(str(env, model).c_str(), b.c_str(),
                                  vb.empty() ? nullptr : vb.c_str(), nullptr);
  if (!s) { g_error = "settings_create returned NULL"; return 0; }
  if (threads > 0) g.settings_set_num_threads(s, threads);
  g.settings_set_cache_dir(s, str(env, cacheDir).c_str());
  // LiteRT-LM 0.18.0 takes the dispatch directory from the main executor settings whenever
  // any tower is on the NPU (the image harness's note), so it is set for either.
  if (b == "npu" || vb == "npu") g.settings_set_dispatch_lib_dir(s, dir.c_str());
  if (vb == "npu") g.settings_set_vision_dispatch_lib_dir(s, dir.c_str());
  if (!vb.empty() && visionTokens > 0) g.settings_set_vision_tokens_per_image(s, visionTokens);
  g.settings_set_max_input_length(s, maxLen);
  Engine* e = g.engine_create(s);
  g.settings_delete(s);
  if (!e) { g_error = "engine_create returned NULL"; return 0; }
  Options* o = g.options_create();
  g.options_set_normalize(o, true);
  g.options_set_insert_special_tokens(o, true);
  g.options_set_input_overflow_strategy(o, 2);  // kLiteRtLmInputOverflowStrategyError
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
