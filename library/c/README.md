# BubblePop C

Standalone C11 CPU inference for BubblePop (768 × 1024). Takes decoded pixels and returns
scored polygons in normalized image coordinates. No Python or ML runtime is required.

## Build

Requires CMake 3.16+ and a C11 compiler (GCC, Clang, or MSVC).

```sh
cmake -S library/c -B build/c -DCMAKE_BUILD_TYPE=Release -DBUBBLE_DETECTOR_TESTS=ON
cmake --build build/c --config Release
ctest --test-dir build/c -C Release --output-on-failure
```

Options:
- `-DBUILD_SHARED_LIBS=ON` — build a shared library (Windows DLL consumers define `BUBBLE_DETECTOR_SHARED`).
- `-DBUBBLE_DETECTOR_SIMD=OFF` — disable AVX2/FMA and NEON kernels.

For CMake integration, call `add_subdirectory(path/to/library/c)` and link `bubblepop`.

Android (NDK):

```sh
cmake -S library/c -B build/android -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DANDROID_STL=none \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DBUILD_SHARED_LIBS=ON
cmake --build build/android
```

## Usage

Load [models/bubblepop_fp16.bin](models/bubblepop_fp16.bin) as bytes, create a detector, and reuse it
across images. The original weight buffer can be freed after creation.

```c
#include <bubblepop.h>
#include <stdio.h>

int detect_page(const void *model, size_t size, const uint8_t *rgba,
                int width, int height, size_t row_bytes) {
    bubble_detector *detector = bubble_detector_create(model, size, 2);
    if (!detector)
        return -1;

    bubble_result result;
    int rc = bubble_detector_detect(detector, rgba, width, height, row_bytes,
                                    BUBBLE_FORMAT_RGBA8, &result);
    if (rc == BUBBLE_DETECTOR_OK) {
        for (uint32_t i = 0; i < result.count; ++i) {
            const bubble_detection *b = &result.bubbles[i];
            printf("%.3f confidence, %u pixels\n", b->confidence, b->area_pixels);
            for (uint32_t j = 0; j < b->point_count; ++j) {
                printf("  %.1f %.1f\n", b->points[j].x * width, b->points[j].y * height);
            }
        }
    }

    bubble_detector_destroy(detector);
    return rc;
}
```

- Formats: `BUBBLE_FORMAT_GRAY8`, `BUBBLE_FORMAT_RGB8`, `BUBBLE_FORMAT_RGBA8`, `BUBBLE_FORMAT_BGRA8` (top-down, alpha ignored).
- Results are sorted by descending confidence; polygon points are normalized to `[0, 1]` and valid until the next call or destroy.
- `threads` (1–16) includes the caller. Use one detector per concurrent thread (~58 MiB with 2 threads).
- Errors: `BUBBLE_DETECTOR_INVALID` (bad arguments), `BUBBLE_DETECTOR_CAPACITY` (contour buffer full).

## Export and Benchmark

```sh
python export.py model.pt --format c --output library/c/models/bubblepop_fp16.bin
```

With `-DBUBBLE_DETECTOR_TESTS=ON` (static build):

```sh
build/c/bubblepop_bench library/c/models/bubblepop_fp16.bin 2 20
python library/c/tests/parity.py build/c/bubblepop_bench
```
