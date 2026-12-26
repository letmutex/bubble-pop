/* Compile the same fixed-shape kernels once for scalar and once for the
   target SIMD ISA. Never enable AVX on the dispatch/portable objects. */
#include "internal.h"

#if defined(BUBBLE_KERNEL_AVX)
#include <immintrin.h>
typedef __m256 vec;
#define V 8
#define load _mm256_loadu_ps
#define store _mm256_storeu_ps
#define splat _mm256_set1_ps
#define add _mm256_add_ps
#define mul _mm256_mul_ps
#define vmax _mm256_max_ps
#define vmin _mm256_min_ps
#define madd _mm256_fmadd_ps
#define RUN bubble_net_simd
#elif defined(BUBBLE_KERNEL_NEON)
#ifdef _MSC_VER
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
typedef float32x4_t vec;
#define V 4
#define load vld1q_f32
#define store vst1q_f32
#define splat vdupq_n_f32
#define add vaddq_f32
#define mul vmulq_f32
#define vmax vmaxq_f32
#define vmin vminq_f32
#define madd(a, b, c) vfmaq_f32(c, a, b)
#define RUN bubble_net_simd
#else
typedef float vec;
#define V 1
#define load(p) (*(p))
#define store(p, v) (*(p) = (v))
#define splat(x) (x)
#define add(a, b) ((a) + (b))
#define mul(a, b) ((a) * (b))
#define madd(a, b, c) ((a) * (b) + (c))
static inline float vmax(float a, float b) { return a > b ? a : b; }
static inline float vmin(float a, float b) { return a < b ? a : b; }
#define RUN bubble_net_scalar
#endif

static inline vec activate(vec v, activation a) {
    if (a == RELU)
        return vmax(splat(0), v);
    if (a == SWISH)
        return mul(v, mul(vmin(splat(6), vmax(splat(0), add(v, splat(3)))), splat(1.0f / 6)));
    return v;
}

/* Six pixels per tile. Reuse each broadcast across two SIMD groups when
   possible. The dense 3x3 layer walks three contiguous 48-element rows. */
static inline void tile(const float *x, int pixel_stride, int row_stride, int rows, int length,
                        const float *weights, const float *bias, float *out, const float *res,
                        int co, activation act, int pair) {
    vec a0 = load(bias), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
    vec b0 = pair ? load(bias + V) : a0, b1 = b0, b2 = b0, b3 = b0, b4 = b0, b5 = b0;
    for (int j = 0; j < rows; j++) {
        const float *r = x + j * row_stride;
        for (int k = 0; k < length; k++, weights += co) {
            vec u = load(weights), v = pair ? load(weights + V) : u;
#define ACC(i)                                                                                     \
    do {                                                                                           \
        vec f = splat(r[k + i * pixel_stride]);                                                    \
        a##i = madd(f, u, a##i);                                                                   \
        if (pair)                                                                                  \
            b##i = madd(f, v, b##i);                                                               \
    } while (0)
            ACC(0);
            ACC(1);
            ACC(2);
            ACC(3);
            ACC(4);
            ACC(5);
#undef ACC
        }
    }
#define WRITE(v, i)                                                                                \
    do {                                                                                           \
        vec val = activate(v, act);                                                                \
        if (res)                                                                                   \
            val = add(val, load(res + (i)));                                                       \
        store(out + (i), val);                                                                     \
    } while (0)
#define DST(j)                                                                                     \
    do {                                                                                           \
        WRITE(a##j, j *co);                                                                        \
        if (pair)                                                                                  \
            WRITE(b##j, j *co + V);                                                                \
    } while (0)
    DST(0);
    DST(1);
    DST(2);
    DST(3);
    DST(4);
    DST(5);
#undef DST
#undef WRITE
}

static inline void point_row(const op *a, const float *x, float *out, const float *res, int ci) {
    int co = a->co;
    for (int p = 0; p < a->w; p += 6) {
        int o = 0;
        for (; o + 2 * V <= co; o += 2 * V)
            tile(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o, res ? res + o : NULL, co,
                 a->act, 1);
        if (o < co)
            tile(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o, res ? res + o : NULL, co,
                 a->act, 0);
        x += 6 * ci;
        out += 6 * co;
        if (res)
            res += 6 * co;
    }
}

static inline void dw3(const float *r0, const float *r1, const float *r2, const float *w,
                       const float *bias, float *out, int c, activation act) {
    for (int i = 0; i < c; i += V) {
        vec v = load(bias + i);
#define ROW(r, j)                                                                                  \
    v = madd(load(r + i), load(w + (j)*c + i), v);                                                 \
    v = madd(load(r + c + i), load(w + ((j) + 1) * c + i), v);                                     \
    v = madd(load(r + 2 * c + i), load(w + ((j) + 2) * c + i), v)
        ROW(r0, 0);
        ROW(r1, 3);
        ROW(r2, 6);
#undef ROW
        store(out + i, activate(v, act));
    }
}

/* Hoist border checks out of the channel loop. Four independent groups
   let the 25 taps overlap without spilling a full image to a pad buffer. */
static void dw5(const op *a, int top, int left, float *dst) {
    int c = a->ci;
    int w = a->w * a->stride;
    int h = a->h * a->stride;
    const float *pixel[25];
    const float *weight[25];
    int count = 0;
    for (int j = 0; j < 5; j++) {
        for (int k = 0; k < 5; k++) {
            int y = top + j;
            int x = left + k;
            if ((unsigned)y < (unsigned)h && (unsigned)x < (unsigned)w) {
                pixel[count] = a->x + (y * w + x) * c;
                weight[count++] = a->weights + (j * 5 + k) * c;
            }
        }
    }
    int i = 0;
    for (; i + 4 * V <= c; i += 4 * V) {
        vec v0 = load(a->bias + i);
        vec v1 = load(a->bias + i + V);
        vec v2 = load(a->bias + i + 2 * V);
        vec v3 = load(a->bias + i + 3 * V);
        for (int j = 0; j < count; j++) {
            const float *x = pixel[j] + i;
            const float *w = weight[j] + i;
            v0 = madd(load(x), load(w), v0);
            v1 = madd(load(x + V), load(w + V), v1);
            v2 = madd(load(x + 2 * V), load(w + 2 * V), v2);
            v3 = madd(load(x + 3 * V), load(w + 3 * V), v3);
        }
        store(dst + i, activate(v0, SWISH));
        store(dst + i + V, activate(v1, SWISH));
        store(dst + i + 2 * V, activate(v2, SWISH));
        store(dst + i + 3 * V, activate(v3, SWISH));
    }
    for (; i < c; i += V) {
        vec v = load(a->bias + i);
        for (int j = 0; j < count; j++)
            v = madd(load(pixel[j] + i), load(weight[j] + i), v);
        store(dst + i, activate(v, SWISH));
    }
}

static void depth_row(const op *a, int y) {
    int c = a->ci;
    int s = a->stride;
    int k = a->k;
    int d = a->dilation;
    int w = a->w * s;
    int h = a->h * s;
    int pad = k / 2 * d;
    float *dst = a->out + y * a->w * c;
    for (int x = 0; x < a->w; x++, dst += c) {
        int left = x * s - pad;
        int top = y * s - pad;
        if (k == 5) {
            dw5(a, top, left, dst);
            continue;
        }
        if (k == 3 && d == 1 && left >= 0 && top >= 0 && left + 2 < w && top + 2 < h) {
            const float *r = a->x + (top * w + left) * c;
            dw3(r, r + w * c, r + 2 * w * c, a->weights, a->bias, dst, c, a->act);
            continue;
        }
        for (int i = 0; i < c; i += V) {
            vec v = load(a->bias + i);
            for (int j = 0; j < k; j++) {
                for (int l = 0; l < k; l++) {
                    int xx = left + l * d;
                    int yy = top + j * d;
                    if ((unsigned)xx < (unsigned)w && (unsigned)yy < (unsigned)h)
                        v = madd(load(a->x + (yy * w + xx) * c + i),
                                 load(a->weights + (j * k + l) * c + i), v);
                }
            }
            store(dst + i, activate(v, a->act));
        }
    }
}

static void spatial_row(const op *a, int y) {
    int w = a->w * a->stride;
    int h = a->h * a->stride;
    int ci = a->ci;
    int top = y * a->stride - 1;
    int x = 0;
    while (x < a->w) {
        float *dst = a->out + (y * a->w + x) * 16;
        int left = x * a->stride - 1;
        if (a->type == STEM && top >= 0 && left >= 0) {
            /* Stride 2 with symmetric padding touches the top and left
               borders only for this even-sized grayscale input. */
            for (int o = 0; o < 16; o += V) {
                vec v = load(a->bias + o);
                for (int j = 0; j < 3; j++) {
                    const float *r = a->x + (top + j) * w + left;
                    const float *f = a->weights + j * 48 + o;
                    v = madd(splat(r[0]), load(f), v);
                    v = madd(splat(r[1]), load(f + 16), v);
                    v = madd(splat(r[2]), load(f + 32), v);
                }
                store(dst + o, activate(v, SWISH));
            }
            x++;
        } else if (a->type == DENSE && left >= 0 && left + 7 < w && top >= 0 && top + 2 < h) {
            for (int o = 0; o < 16; o += 2 * V) {
                tile(a->x + (top * w + left) * 16, 16, w * 16, 3, 48, a->weights + o, a->bias + o,
                     dst + o, NULL, 16, RELU, 1);
            }
            x += 6;
        } else {
            for (int o = 0; o < 16; o += V) {
                vec v = load(a->bias + o);
                for (int j = 0; j < 3; j++) {
                    for (int l = 0; l < 3; l++) {
                        int xx = left + l;
                        int yy = top + j;
                        if ((unsigned)xx >= (unsigned)w || (unsigned)yy >= (unsigned)h)
                            continue;
                        for (int i = 0; i < ci; i++)
                            v = madd(splat(a->x[(yy * w + xx) * ci + i]),
                                     load(a->weights + ((j * 3 + l) * ci + i) * 16 + o), v);
                    }
                }
                store(dst + o, activate(v, a->act));
            }
            ++x;
        }
    }
}

/* Half-pixel centers: every even output samples 1/4 of its left neighbor,
   every odd output 1/4 of its right neighbor. Replicate at image edges. */
static void resize_row(const op *a, int y, float *row) {
    int c = a->fused;
    int ci = a->ci;
    int w = a->w;
    if ((unsigned)y >= (unsigned)a->h) {
        memset(row, 0, (w + 2) * c * sizeof(float));
        return;
    }
    memset(row, 0, c * sizeof(float));
    memset(row + (w + 1) * c, 0, c * sizeof(float));
    int yy = y == 0 || y == a->h - 1 ? y / 2 : y / 2 + (y % 2 ? 1 : -1);
    const float *r = a->x + y / 2 * (w / 2) * ci;
    const float *s = a->x + yy * (w / 2) * ci;
    for (int x = 0; x < w; x++) {
        int xx = x == 0 || x == w - 1 ? x / 2 : x / 2 + (x % 2 ? 1 : -1);
        float *dst = row + (x + 1) * c;
        for (int i = 0; i < ci; i += V) {
            int p = x / 2 * ci + i;
            int q = xx * ci + i;
            vec u = madd(load(r + p), splat(.75f), mul(load(r + q), splat(.25f)));
            vec v = madd(load(s + p), splat(.75f), mul(load(s + q), splat(.25f)));
            store(dst + i, madd(u, splat(.75f), mul(v, splat(.25f))));
        }
        memcpy(dst + ci, a->skip + (y * w + x) * (c - ci), (c - ci) * sizeof(float));
    }
}

static void decoder(const op *a, int first, int end, float *buf) {
    int c = a->fused;
    int len = (a->w + 2) * c;
    float *r0 = buf;
    float *r1 = buf + len;
    float *r2 = buf + 2 * len;
    float *dw = buf + 3 * len;
    resize_row(a, first - 1, r0);
    resize_row(a, first, r1);
    for (int y = first; y < end; y++) {
        resize_row(a, y + 1, r2);
        for (int i = 0; i < a->w * c; i += c)
            dw3(r0 + i, r1 + i, r2 + i, a->dw, a->db, dw + i, c, RELU);
        point_row(a, dw, a->out + y * a->w * a->co, NULL, c);
        float *tmp = r0;
        r0 = r1;
        r1 = r2;
        r2 = tmp;
    }
}

void RUN(const op *a, int first, int end, float *buf) {
    if (a->type == DECODE) {
        decoder(a, first, end, buf);
        return;
    }
    for (int y = first; y < end; y++) {
        if (a->type == POINTWISE) {
            int off = y * a->w * a->co;
            point_row(a, a->x + y * a->w * a->ci, a->out + off, a->skip ? a->skip + off : NULL,
                      a->ci);
        } else if (a->type == DEPTH) {
            depth_row(a, y);
        } else {
            spatial_row(a, y);
        }
    }
}
