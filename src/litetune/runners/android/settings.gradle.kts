// litetune's Android device runner (litetune.npu_qualcomm builds it; see app/build.gradle.kts).
pluginManagement {
    repositories { google(); mavenCentral(); gradlePluginPortal() }
}
dependencyResolutionManagement {
    repositories { google(); mavenCentral() }
}
rootProject.name = "litetune-device-runner"
include(":app")
