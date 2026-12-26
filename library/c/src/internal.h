#ifndef BUBBLE_INTERNAL_H
#define BUBBLE_INTERNAL_H

#include "bubblepop.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    W = 768,
    H = 1024,
    N = W * H,
    HALF = N / 4,
    MAX_THREADS = 16,
    PARAMS = 923484,
    /* The widest live image pair is two half-resolution 24-channel maps.
       Remaining space holds all skip maps and one residual. */
    ARENA = 2 * HALF * 24 + HALF * 16 + N / 16 * 16 + N / 64 * 24 + N / 256 * 48 + N / 64 * 24,
    /* Three rolling decoder rows with zero halos, one depthwise output. */
    SCRATCH = 4 * (W / 2 + 2) * 48,
};

typedef enum {
    LINEAR,
    RELU,
    SWISH,
} activation;

typedef enum {
    POINTWISE,
    DEPTH,
    STEM,
    DENSE,
    DECODE,
    SEPARABLE,
    HEAD_PROJ,
    HEADS,
    GATE,
} kind;

typedef struct {
    kind type;
    int w;
    int h;
    int ci;
    int co;
    int k;
    int stride;
    int dilation;
    activation act;
    const float *x;
    const float *weights;
    const float *bias;
    const float *skip;
    float *out;
    /* DECODE: first ci channels come from x, remainder from skip. */
    int fused;
    const float *dw;
    const float *db;
    const float *projection;
} op;

typedef void (*kernel)(const op *, int, int, float *);
typedef struct pool pool;

struct bubble_detector {
    pool *workers;
    kernel run;
    void *storage;
    float *params;
    float *arena;
    float *scratch;
};

typedef struct {
    int left;
    int top;
    int w;
    int h;
    float scale;
} letterbox;

pool *bubble_pool_create(int threads);
void bubble_pool_free(pool *workers);
void bubble_net_execute(bubble_detector *detector, const op *layer);
void bubble_net_scalar(const op *layer, int first, int end, float *buf);
void bubble_net_simd(const op *layer, int first, int end, float *buf);
letterbox bubble_detector_prepare(float *dst, const uint8_t *src, int width, int height,
                                  size_t stride, bubble_format format);
void bubble_net_forward(bubble_detector *detector);
int bubble_detector_extract(float *logits, letterbox box, float threshold, bubble_result *result);

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-fminf(20.0f, fmaxf(-20.0f, x))));
}

#endif
