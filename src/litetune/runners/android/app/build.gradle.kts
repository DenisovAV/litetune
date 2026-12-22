import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// litetune's Android device runner: LiteRT-LM's EmbeddingEngine, Engine and Conversation C API
// from flutter_edge_ai's native-v0.21.0 Android archive (libLiteRtLm.so, LiteRT-LM 0.21.0, and
// libLiteRtDispatch_Qualcomm.so) and Qualcomm's QNN runtime 2.53.0 AAR. Neither is in this
// directory: litetune.npu_qualcomm downloads both, holds each to its pinned sha256, and puts
// the two libraries in src/main/jniLibs/arm64-v8a and the AAR in
// libs/ of a copy of this directory before it runs Gradle. Ported from the hand-made harnesses
// the measurements ran (measurements/2026-10-31-eg2-npu-aot/harness, which took the QNN
// runtime from Maven Central by version, and 2026-11-04-eg2-image-npu/harness).
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.litetune.runner"
    compileSdk = 36
    ndkVersion = "29.0.14206865"
    defaultConfig {
        applicationId = "dev.litetune.runner"
        // Build.SOC_MODEL, which run.json records, is API 31.
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.22.1" } }
    // The dispatch loads libQnnHtp/libQnnSystem from nativeLibraryDir and puts that directory
    // on ADSP_LIBRARY_PATH for the Skels (the measured runs' log: "Configuring
    // ADSP_LIBRARY_PATH with dir: .../lib/arm64"), so they must be real files there: legacy
    // packaging extracts them. The QNN set flutter_edge_ai ships for AOT models: libQnnHtp,
    // libQnnSystem, V73/V75/V79/V81 Stub and Skel (flutter_edge_ai's npu_stacks.dart,
    // qnnRuntimeLibs); the AAR's other libraries, the 2.53.0 AAR's V85 pair among them, are
    // left out.
    packaging {
        jniLibs {
            useLegacyPackaging = true
            excludes += listOf("**/libQnnHtpPrepare.so", "**/libQnnGpu.so", "**/libQnnDsp*.so",
                "**/libQnnHtpV66*.so", "**/libQnnHtpV68*.so", "**/libQnnHtpV69*.so",
                "**/libQnnHtpV85*.so")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin { compilerOptions { jvmTarget.set(JvmTarget.JVM_17) } }

dependencies {
    // com.qualcomm.qti:qnn-runtime:2.53.0, the file Maven Central serves, pinned by litetune.
    implementation(files("libs/qnn-runtime-2.53.0.aar"))
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
}
