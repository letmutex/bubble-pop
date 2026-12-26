#include "common.h"
#include "internal.h"

#ifdef _WIN32
#include <windows.h>

static double now(void) {
    LARGE_INTEGER count;
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return 1000.0 * count.QuadPart / freq.QuadPart;
}
#else
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000.0 * t.tv_sec + 1e-6 * t.tv_nsec;
}
#endif

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "bubblepop_bench model.bin [threads] [runs] [768x1024.gray] [logits.f32]\n");
        return 1;
    }

    int threads = argc > 2 ? atoi(argv[2]) : 1;
    int runs = argc > 3 ? atoi(argv[3]) : 5;
    CHECK(runs > 0);

    size_t size;
    void *weights = read_file(argv[1], &size);
    bubble_detector *detector = bubble_detector_create(weights, size, threads);
    CHECK(detector);
    free(weights);

    uint8_t *pixels;
    if (argc > 4) {
        pixels = read_file(argv[4], &size);
        CHECK(size == N);
    } else {
        pixels = malloc(N);
        CHECK(pixels);
        memset(pixels, 255, N);
    }

    bubble_result result;
    double pre = 0;
    double infer = 0;
    double post = 0;
    for (int i = -1; i < runs; i++) {
        double start = now();
        letterbox box =
            bubble_detector_prepare(detector->arena, pixels, W, H, W, BUBBLE_FORMAT_GRAY8);
        double t1 = now();
        bubble_net_forward(detector);
        double t2 = now();
        CHECK(bubble_detector_extract(detector->arena, box, .60f, &result) == BUBBLE_DETECTOR_OK);
        double t3 = now();
        if (i >= 0) {
            pre += t1 - start;
            infer += t2 - t1;
            post += t3 - t2;
        }
    }

#ifdef BUBBLE_DETECTOR_NEON
    const char *backend = "SIMD";
#else
    const char *backend = detector->run == bubble_net_scalar ? "scalar" : "SIMD";
#endif
    printf("%s %d threads, %d runs: pre %.2f ms, inference %.2f ms, post %.2f ms, total %.2f ms, "
           "%u bubbles\n",
           backend, threads, runs, pre / runs,
           infer / runs, post / runs, (pre + infer + post) / runs, result.count);

    if (argc > 5) {
        FILE *f = fopen(argv[5], "wb");
        CHECK(f && fwrite(detector->arena, sizeof(float), HALF * 2, f) == HALF * 2);
        fclose(f);
    }

    bubble_detector_destroy(detector);
    free(pixels);
    return 0;
}
