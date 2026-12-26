cmake_minimum_required(VERSION 3.16)
project(bubblepop VERSION 1.0 LANGUAGES C)

option(BUBBLE_DETECTOR_SIMD "Use architecture-specific kernels when available" ON)
option(BUBBLE_DETECTOR_TESTS "Build smoke tests and benchmark" OFF)

find_package(Threads REQUIRED)

add_library(bubblepop
    src/bubblepop.c
    src/threads.c
    src/model.c
    src/preprocess.c
    src/postprocess.c
)
target_include_directories(bubblepop PUBLIC include)
target_compile_features(bubblepop PUBLIC c_std_11)
set_target_properties(bubblepop PROPERTIES C_VISIBILITY_PRESET hidden)
target_link_libraries(bubblepop PRIVATE Threads::Threads)
if(NOT WIN32)
    target_link_libraries(bubblepop PRIVATE m)
endif()
if(BUILD_SHARED_LIBS)
    target_compile_definitions(bubblepop
        PRIVATE BUBBLE_DETECTOR_BUILD
        PUBLIC BUBBLE_DETECTOR_SHARED
    )
    # Retain debug symbols in Debug and RelWithDebInfo builds.
    if(ANDROID OR MINGW OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(bubblepop PRIVATE "$<$<OR:$<CONFIG:Release>,$<CONFIG:MinSizeRel>>:-Wl,-s>")
    endif()
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" arch)
if(CMAKE_GENERATOR_PLATFORM)
    string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" arch)
elseif(CMAKE_OSX_ARCHITECTURES)
    string(TOLOWER "${CMAKE_OSX_ARCHITECTURES}" arch)
endif()

set(neon_only OFF)
if(BUBBLE_DETECTOR_SIMD AND arch MATCHES "^(x86_64|amd64|x64|arm64|aarch64)$")
    add_library(bubblepop_vector OBJECT src/kernels.c)
    target_include_directories(bubblepop_vector PRIVATE include)
    target_compile_features(bubblepop_vector PRIVATE c_std_11)
    set_target_properties(bubblepop_vector PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_VISIBILITY_PRESET hidden
    )
    if(arch MATCHES "^(arm64|aarch64)$")
        set(neon_only ON)
        target_compile_definitions(bubblepop_vector PRIVATE BUBBLE_KERNEL_NEON)
        target_compile_definitions(bubblepop PRIVATE BUBBLE_DETECTOR_NEON)
    else()
        target_compile_definitions(bubblepop_vector PRIVATE BUBBLE_KERNEL_AVX)
        target_compile_definitions(bubblepop PRIVATE BUBBLE_DETECTOR_AVX)
        if(MSVC)
            target_compile_options(bubblepop_vector PRIVATE /arch:AVX2)
        else()
            target_compile_options(bubblepop_vector PRIVATE -mavx2 -mfma)
        endif()
    endif()
    target_sources(bubblepop PRIVATE $<TARGET_OBJECTS:bubblepop_vector>)
endif()

if(neon_only)
    # All convolution code is in bubblepop_vector. Keep Clang from cloning
    # and unrolling the format-specific input loops in the remaining code.
    if(CMAKE_C_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
        target_compile_options(bubblepop PRIVATE "$<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-Os>")
        if(ANDROID)
            # Use inline Armv8 atomics for the worker counters. Otherwise
            # these few operations pull CPU feature detection into the .so.
            include(CheckCCompilerFlag)
            check_c_compiler_flag("-mno-outline-atomics" BUBBLE_HAS_INLINE_ATOMICS)
            if(BUBBLE_HAS_INLINE_ATOMICS)
                target_compile_options(bubblepop PRIVATE -mno-outline-atomics)
            endif()
        endif()
    endif()
else()
    target_sources(bubblepop PRIVATE src/kernels.c)
    # Avoid excessive unrolling of the portable fallback. The separate
    # AVX2 object keeps the toolchain's full release optimization level.
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
        target_compile_options(bubblepop PRIVATE "$<$<CONFIG:Release>:-O2>")
    endif()
endif()

if(BUBBLE_DETECTOR_TESTS)
    enable_testing()
    add_executable(bubblepop_test tests/test.c)
    target_link_libraries(bubblepop_test PRIVATE bubblepop)
    add_test(NAME smoke COMMAND bubblepop_test "${CMAKE_CURRENT_SOURCE_DIR}/models/bubblepop_fp16.bin")

    if(NOT BUILD_SHARED_LIBS)
        add_executable(bubblepop_components tests/components.c)
        target_include_directories(bubblepop_components PRIVATE src)
        target_link_libraries(bubblepop_components PRIVATE bubblepop)
        add_test(NAME components COMMAND bubblepop_components)

        add_executable(bubblepop_bench tests/benchmark.c)
        target_include_directories(bubblepop_bench PRIVATE src)
        target_link_libraries(bubblepop_bench PRIVATE bubblepop)
        if(neon_only)
            target_compile_definitions(bubblepop_bench PRIVATE BUBBLE_DETECTOR_NEON)
        endif()
    endif()
endif()
