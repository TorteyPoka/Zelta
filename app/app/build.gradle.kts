plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "org.zelta.guard"
    compileSdk = 35
    defaultConfig {
        applicationId = "org.zelta.guard"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    testOptions.unitTests {
        isIncludeAndroidResources = true
        all { test -> listOf("zelta.python", "zelta.shots").forEach { k ->
            System.getProperty(k)?.let { test.systemProperty(k, it) }
        } }
    }
}

kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

val onnxVersion = "1.32.0"
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:$onnxVersion")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:$onnxVersion")   // same API, for this computer
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.16")
}
