plugins {
    id("com.android.library")
    id("com.vanniktech.maven.publish")
}

dependencies {
    api(project(":core"))
}

android {
    namespace = "letmutex.bubblepop.runtime.c"
    compileSdk = 37
    ndkVersion = "28.2.13676358"

    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
        externalNativeBuild {
            cmake {
                arguments += "-DANDROID_STL=none"
            }
        }
    }

    androidResources {
        noCompress += "bin"
    }

    sourceSets {
        getByName("main") {
            assets.directories.add("../../c/models")
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/c/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
