pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "bubblepop"
include(":core")
include(":runtime-bubblepop")
include(":runtime-c")
include(":runtime-yolo")
include(":sample:androidApp")
