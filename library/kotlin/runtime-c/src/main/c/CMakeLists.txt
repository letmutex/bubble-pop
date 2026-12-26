cmake_minimum_required(VERSION 3.22.1)
project(bubblepop_c_jni LANGUAGES C)

set(C_ENGINE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../c")
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory("${C_ENGINE}" engine)
# Keep the engine's size settings for release builds. Use full optimization
# for the vector kernels in both the sample and the packaged library.
target_compile_options(bubblepop PRIVATE "$<$<CONFIG:Debug>:-O3>")
if(TARGET bubblepop_vector)
    target_compile_options(bubblepop_vector PRIVATE -O3)
endif()

add_library(bubblepop_c_jni SHARED runtime.c)
target_include_directories(bubblepop_c_jni PRIVATE "${C_ENGINE}/src")
target_link_libraries(bubblepop_c_jni PRIVATE bubblepop android jnigraphics)
target_link_options(bubblepop_c_jni PRIVATE "-Wl,--exclude-libs,ALL")
