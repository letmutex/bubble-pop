#include "internal.h"

#ifdef BUBBLE_DETECTOR_AVX
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>

__attribute__((target("xsave"))) static int os_avx(void) { return (_xgetbv(0) & 6) == 6; }
#endif

static int has_avx(void) {
#ifdef _MSC_VER
    int r[4];
    __cpuid(r, 1);
    const int required = (1 << 27) | (1 << 28) | (1 << 12);
    if ((r[2] & required) != required || (_xgetbv(0) & 6) != 6)
        return 0;
    __cpuidex(r, 7, 0);
    return (r[1] & 32) != 0;
#else
    unsigned a, b, c, d;
    const unsigned required = bit_OSXSAVE | bit_AVX | bit_FMA;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & required) == required && os_avx() &&
           __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_AVX2);
#endif
}
#endif

static const uint8_t MODEL_MAGIC[16] = "BUBBLEPOP_MODEL";
enum {
    MODEL_VERSION = 1,
    MODEL_HEADER_SIZE = 24,
};

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Expand little-endian binary16 once, including subnormals. */
static float unpack(unsigned bits) {
    int exp = (bits >> 10) & 31;
    unsigned mant = bits & 1023;
    float v;
    if (!exp) {
        v = (float)mant * 0x1p-24f;
    } else {
        uint32_t word = ((uint32_t)(exp + 112) << 23) | (mant << 13);
        memcpy(&v, &word, sizeof v);
    }
    return bits & 32768 ? -v : v;
}

bubble_detector *bubble_detector_create(const void *weights, size_t size, int threads) {
    const uint8_t *p = weights;
    if (!p || size != MODEL_HEADER_SIZE + 2 * PARAMS ||
        memcmp(p, MODEL_MAGIC, sizeof MODEL_MAGIC) || read_u32_le(p + 16) != MODEL_VERSION ||
        threads < 1 || threads > MAX_THREADS)
        return NULL;

    uint32_t hash = 2166136261u;
    for (size_t i = MODEL_HEADER_SIZE; i < size; ++i)
        hash = (hash ^ p[i]) * 16777619u;
    if (read_u32_le(p + 20) != hash)
        return NULL;

    bubble_detector *detector = calloc(1, sizeof *detector);
    if (!detector)
        return NULL;

    detector->storage = malloc((ARENA + threads * SCRATCH + PARAMS) * sizeof(float) + 63);
    if (!detector->storage) {
        free(detector);
        return NULL;
    }

    detector->arena = (float *)(((uintptr_t)detector->storage + 63) & ~(uintptr_t)63);
    detector->scratch = detector->arena + ARENA;
    detector->params = detector->scratch + threads * SCRATCH;

    const uint8_t *params = p + MODEL_HEADER_SIZE;
    for (int i = 0; i < PARAMS; i++) {
        unsigned bits = params[2 * i] + 256u * params[2 * i + 1];
        if ((bits & 0x7c00) == 0x7c00) {
            bubble_detector_destroy(detector);
            return NULL;
        }
        detector->params[i] = unpack(bits);
    }

#if defined(BUBBLE_DETECTOR_NEON)
    detector->run = bubble_net_simd; /* Advanced SIMD is mandatory on AArch64. */
#elif defined(BUBBLE_DETECTOR_AVX)
    detector->run = has_avx() ? bubble_net_simd : bubble_net_scalar;
#else
    detector->run = bubble_net_scalar;
#endif

    if (threads > 1 && !(detector->workers = bubble_pool_create(threads))) {
        bubble_detector_destroy(detector);
        return NULL;
    }
    return detector;
}

void bubble_detector_destroy(bubble_detector *detector) {
    if (!detector)
        return;
    bubble_pool_free(detector->workers);
    free(detector->storage);
    free(detector);
}

int bubble_detector_detect(bubble_detector *detector, const uint8_t *pixels, int width, int height,
                           size_t stride, bubble_format format, bubble_result *result) {
    if (!result)
        return BUBBLE_DETECTOR_INVALID;
    result->count = 0;
    result->bubbles = NULL;

    if (!detector || !pixels || width <= 0 || height <= 0 || (unsigned)format > BUBBLE_FORMAT_BGRA8)
        return BUBBLE_DETECTOR_INVALID;

    size_t bytes_per_pixel = format == BUBBLE_FORMAT_GRAY8  ? 1
                             : format == BUBBLE_FORMAT_RGB8 ? 3
                                                            : 4;
    if ((size_t)width > SIZE_MAX / bytes_per_pixel || stride < (size_t)width * bytes_per_pixel ||
        (size_t)(height - 1) > (SIZE_MAX - (size_t)width * bytes_per_pixel) / stride)
        return BUBBLE_DETECTOR_INVALID;

    letterbox box = bubble_detector_prepare(detector->arena, pixels, width, height, stride, format);
    bubble_net_forward(detector);
    return bubble_detector_extract(detector->arena, box, .60f, result);
}
