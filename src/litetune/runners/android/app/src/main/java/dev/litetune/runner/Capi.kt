package dev.litetune.runner

/** LiteRT-LM's EmbeddingEngine C API through capi_shim.cpp. */
object Capi {
    init { System.loadLibrary("litetune_runner_capi") }
    @JvmStatic external fun lastError(): String
    /** visionBackend "" = no vision executor; visionTokens <= 0 = the model's default. */
    @JvmStatic external fun create(lib: String, model: String, backend: String, visionBackend: String,
                                   dispatchDir: String, cacheDir: String, threads: Int, maxLen: Int,
                                   visionTokens: Int): Long
    /** The text as UTF-8 bytes. */
    @JvmStatic external fun embed(handle: Long, text: ByteArray): FloatArray?
    /** Encoded picture file bytes (JPEG/PNG). */
    @JvmStatic external fun embedImage(handle: Long, bytes: ByteArray): FloatArray?
    @JvmStatic external fun destroy(handle: Long)
}
