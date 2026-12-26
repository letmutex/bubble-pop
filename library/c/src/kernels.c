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

/* Six pixels per tile. On AArch64 NEON, use 4-wide (16-output) tiles when
   possible to cut input reloads in half (24 accumulators + 4 weights fit in
   32 registers) and indexed FMLA to eliminate scalar broadcast ops. */
#if defined(BUBBLE_KERNEL_NEON)
/* 4 pixels x 16 outputs = 16 accumulators + 4 input vectors + 4 weight vectors
   = 24 registers (fits comfortably in 32 AArch64 NEON registers with zero spills). */
static inline void tile4(const float *restrict x, int pixel_stride, int row_stride, int rows,
                         int length, const float *restrict weights, const float *restrict bias,
                         float *restrict out, const float *res, int co, activation act) {
    vec a0 = load(bias), b0 = load(bias + 4), c0 = load(bias + 8), d0 = load(bias + 12);
    vec a1 = a0, b1 = b0, c1 = c0, d1 = d0;
    vec a2 = a0, b2 = b0, c2 = c0, d2 = d0;
    vec a3 = a0, b3 = b0, c3 = c0, d3 = d0;

    for (int j = 0; j < rows; j++) {
        const float *r = x + j * row_stride;
        int k = 0;
        for (; k + 4 <= length; k += 4) {
            vec x0 = load(r + k);
            vec x1 = load(r + k + pixel_stride);
            vec x2 = load(r + k + 2 * pixel_stride);
            vec x3 = load(r + k + 3 * pixel_stride);
#define LANE(l)                                                                                    \
    do {                                                                                           \
        vec u = load(weights), v = load(weights + 4), w = load(weights + 8),                       \
            z = load(weights + 12);                                                                \
        a0 = vfmaq_laneq_f32(a0, u, x0, l);                                                        \
        b0 = vfmaq_laneq_f32(b0, v, x0, l);                                                        \
        c0 = vfmaq_laneq_f32(c0, w, x0, l);                                                        \
        d0 = vfmaq_laneq_f32(d0, z, x0, l);                                                        \
        a1 = vfmaq_laneq_f32(a1, u, x1, l);                                                        \
        b1 = vfmaq_laneq_f32(b1, v, x1, l);                                                        \
        c1 = vfmaq_laneq_f32(c1, w, x1, l);                                                        \
        d1 = vfmaq_laneq_f32(d1, z, x1, l);                                                        \
        a2 = vfmaq_laneq_f32(a2, u, x2, l);                                                        \
        b2 = vfmaq_laneq_f32(b2, v, x2, l);                                                        \
        c2 = vfmaq_laneq_f32(c2, w, x2, l);                                                        \
        d2 = vfmaq_laneq_f32(d2, z, x2, l);                                                        \
        a3 = vfmaq_laneq_f32(a3, u, x3, l);                                                        \
        b3 = vfmaq_laneq_f32(b3, v, x3, l);                                                        \
        c3 = vfmaq_laneq_f32(c3, w, x3, l);                                                        \
        d3 = vfmaq_laneq_f32(d3, z, x3, l);                                                        \
        weights += co;                                                                             \
    } while (0)
            LANE(0);
            LANE(1);
            LANE(2);
            LANE(3);
#undef LANE
        }
        for (; k < length; k++, weights += co) {
            vec u = load(weights), v = load(weights + 4), w = load(weights + 8),
                z = load(weights + 12);
#define STEP(i)                                                                                    \
    do {                                                                                           \
        vec f = splat(r[k + i * pixel_stride]);                                                    \
        a##i = madd(f, u, a##i);                                                                   \
        b##i = madd(f, v, b##i);                                                                   \
        c##i = madd(f, w, c##i);                                                                   \
        d##i = madd(f, z, d##i);                                                                   \
    } while (0)
            STEP(0);
            STEP(1);
            STEP(2);
            STEP(3);
#undef STEP
        }
    }

#define WRITE4(v, i)                                                                               \
    do {                                                                                           \
        vec val = activate(v, act);                                                                \
        if (res)                                                                                   \
            val = add(val, load(res + (i)));                                                       \
        store(out + (i), val);                                                                     \
    } while (0)
#define DST4(j)                                                                                    \
    do {                                                                                           \
        WRITE4(a##j, (j)*co);                                                                      \
        WRITE4(b##j, (j)*co + 4);                                                                  \
        WRITE4(c##j, (j)*co + 8);                                                                  \
        WRITE4(d##j, (j)*co + 12);                                                                 \
    } while (0)
    DST4(0);
    DST4(1);
    DST4(2);
    DST4(3);
#undef DST4
#undef WRITE4
}
static inline void tile2_px4(const float *restrict x, int pixel_stride, int row_stride, int rows,
                             int length, const float *restrict weights, const float *restrict bias,
                             float *restrict out, const float *res, int co, activation act,
                             int pair) {
    vec a0 = load(bias), a1 = a0, a2 = a0, a3 = a0;
    vec b0 = pair ? load(bias + V) : a0, b1 = b0, b2 = b0, b3 = b0;
    for (int j = 0; j < rows; j++) {
        const float *r = x + j * row_stride;
        int k = 0;
        for (; k + 4 <= length; k += 4) {
            vec x0 = load(r + k);
            vec x1 = load(r + k + pixel_stride);
            vec x2 = load(r + k + 2 * pixel_stride);
            vec x3 = load(r + k + 3 * pixel_stride);
#define LANE2_4(l)                                                                                 \
    do {                                                                                           \
        vec u = load(weights), v = pair ? load(weights + V) : u;                                   \
        a0 = vfmaq_laneq_f32(a0, u, x0, l);                                                        \
        a1 = vfmaq_laneq_f32(a1, u, x1, l);                                                        \
        a2 = vfmaq_laneq_f32(a2, u, x2, l);                                                        \
        a3 = vfmaq_laneq_f32(a3, u, x3, l);                                                        \
        if (pair) {                                                                                \
            b0 = vfmaq_laneq_f32(b0, v, x0, l);                                                    \
            b1 = vfmaq_laneq_f32(b1, v, x1, l);                                                    \
            b2 = vfmaq_laneq_f32(b2, v, x2, l);                                                    \
            b3 = vfmaq_laneq_f32(b3, v, x3, l);                                                    \
        }                                                                                          \
        weights += co;                                                                             \
    } while (0)
            LANE2_4(0);
            LANE2_4(1);
            LANE2_4(2);
            LANE2_4(3);
#undef LANE2_4
        }
        for (; k < length; k++, weights += co) {
            vec u = load(weights), v = pair ? load(weights + V) : u;
#define ACC4(i)                                                                                    \
    do {                                                                                           \
        vec f = splat(r[k + i * pixel_stride]);                                                    \
        a##i = madd(f, u, a##i);                                                                   \
        if (pair)                                                                                  \
            b##i = madd(f, v, b##i);                                                               \
    } while (0)
            ACC4(0);
            ACC4(1);
            ACC4(2);
            ACC4(3);
#undef ACC4
        }
    }
#define WRITE2_4(v, i)                                                                             \
    do {                                                                                           \
        vec val = activate(v, act);                                                                \
        if (res)                                                                                   \
            val = add(val, load(res + (i)));                                                       \
        store(out + (i), val);                                                                     \
    } while (0)
#define DST2_4(j)                                                                                  \
    do {                                                                                           \
        WRITE2_4(a##j, (j)*co);                                                                    \
        if (pair)                                                                                  \
            WRITE2_4(b##j, (j)*co + V);                                                            \
    } while (0)
    DST2_4(0);
    DST2_4(1);
    DST2_4(2);
    DST2_4(3);
#undef DST2_4
#undef WRITE2_4
}
#endif

static inline void tile(const float *restrict x, int pixel_stride, int row_stride, int rows,
                        int length, const float *restrict weights, const float *restrict bias,
                        float *restrict out, const float *res, int co, activation act, int pair) {
    vec a0 = load(bias), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
    vec b0 = pair ? load(bias + V) : a0, b1 = b0, b2 = b0, b3 = b0, b4 = b0, b5 = b0;
    for (int j = 0; j < rows; j++) {
        const float *r = x + j * row_stride;
        int k = 0;
#if defined(BUBBLE_KERNEL_NEON)
        for (; k + 4 <= length; k += 4) {
            vec x0 = load(r + k);
            vec x1 = load(r + k + pixel_stride);
            vec x2 = load(r + k + 2 * pixel_stride);
            vec x3 = load(r + k + 3 * pixel_stride);
            vec x4 = load(r + k + 4 * pixel_stride);
            vec x5 = load(r + k + 5 * pixel_stride);
#define LANE2(l)                                                                                   \
    do {                                                                                           \
        vec u = load(weights), v = pair ? load(weights + V) : u;                                   \
        a0 = vfmaq_laneq_f32(a0, u, x0, l);                                                        \
        a1 = vfmaq_laneq_f32(a1, u, x1, l);                                                        \
        a2 = vfmaq_laneq_f32(a2, u, x2, l);                                                        \
        a3 = vfmaq_laneq_f32(a3, u, x3, l);                                                        \
        a4 = vfmaq_laneq_f32(a4, u, x4, l);                                                        \
        a5 = vfmaq_laneq_f32(a5, u, x5, l);                                                        \
        if (pair) {                                                                                \
            b0 = vfmaq_laneq_f32(b0, v, x0, l);                                                    \
            b1 = vfmaq_laneq_f32(b1, v, x1, l);                                                    \
            b2 = vfmaq_laneq_f32(b2, v, x2, l);                                                    \
            b3 = vfmaq_laneq_f32(b3, v, x3, l);                                                    \
            b4 = vfmaq_laneq_f32(b4, v, x4, l);                                                    \
            b5 = vfmaq_laneq_f32(b5, v, x5, l);                                                    \
        }                                                                                          \
        weights += co;                                                                             \
    } while (0)
            LANE2(0);
            LANE2(1);
            LANE2(2);
            LANE2(3);
#undef LANE2
        }
#endif
        for (; k < length; k++, weights += co) {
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
#if defined(BUBBLE_KERNEL_NEON)
    if (co >= 4 * V) {
        for (int p = 0; p < a->w; p += 4) {
            int o = 0;
            for (; o + 4 * V <= co; o += 4 * V)
                tile4(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o, res ? res + o : NULL,
                      co, a->act);
            for (; o + 2 * V <= co; o += 2 * V)
                tile2_px4(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o,
                          res ? res + o : NULL, co, a->act, 1);
            if (o < co)
                tile2_px4(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o,
                          res ? res + o : NULL, co, a->act, 0);
            x += 4 * ci;
            out += 4 * co;
            if (res)
                res += 4 * co;
        }
        return;
    }
#endif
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

static inline void dw3_row(const float *restrict r0, const float *restrict r1,
                           const float *restrict r2, const float *restrict w,
                           const float *restrict bias, float *restrict out, int width, int stride,
                           int c, activation act) {
    for (int i = 0; i < c; i += V) {
        vec b = load(bias + i);
        vec w0 = load(w + i);
        vec w1 = load(w + c + i);
        vec w2 = load(w + 2 * c + i);
        vec w3 = load(w + 3 * c + i);
        vec w4 = load(w + 4 * c + i);
        vec w5 = load(w + 5 * c + i);
        vec w6 = load(w + 6 * c + i);
        vec w7 = load(w + 7 * c + i);
        vec w8 = load(w + 8 * c + i);
        const float *p0 = r0 + i;
        const float *p1 = r1 + i;
        const float *p2 = r2 + i;
        float *dst = out + i;
        if (stride == 1) {
            int x = 0;
            vec a0 = load(p0), a1 = load(p0 + c);
            vec b0 = load(p1), b1 = load(p1 + c);
            vec c0 = load(p2), c1 = load(p2 + c);
            for (; x + 1 < width; x += 2) {
                vec a2 = load(p0 + (x + 2) * c);
                vec a3 = load(p0 + (x + 3) * c);
                vec b2 = load(p1 + (x + 2) * c);
                vec b3 = load(p1 + (x + 3) * c);
                vec c2 = load(p2 + (x + 2) * c);
                vec c3 = load(p2 + (x + 3) * c);

                vec v0 = madd(a0, w0, b);
                vec v1 = madd(a1, w0, b);
                v0 = madd(a1, w1, v0);
                v1 = madd(a2, w1, v1);
                v0 = madd(a2, w2, v0);
                v1 = madd(a3, w2, v1);
                v0 = madd(b0, w3, v0);
                v1 = madd(b1, w3, v1);
                v0 = madd(b1, w4, v0);
                v1 = madd(b2, w4, v1);
                v0 = madd(b2, w5, v0);
                v1 = madd(b3, w5, v1);
                v0 = madd(c0, w6, v0);
                v1 = madd(c1, w6, v1);
                v0 = madd(c1, w7, v0);
                v1 = madd(c2, w7, v1);
                v0 = madd(c2, w8, v0);
                v1 = madd(c3, w8, v1);

                store(dst + x * c, activate(v0, act));
                store(dst + (x + 1) * c, activate(v1, act));
                a0 = a2;
                a1 = a3;
                b0 = b2;
                b1 = b3;
                c0 = c2;
                c1 = c3;
            }
            for (; x < width; x++) {
                vec a2 = load(p0 + (x + 2) * c);
                vec b2 = load(p1 + (x + 2) * c);
                vec c2 = load(p2 + (x + 2) * c);
                vec v = madd(a0, w0, b);
                v = madd(a1, w1, v);
                v = madd(a2, w2, v);
                v = madd(b0, w3, v);
                v = madd(b1, w4, v);
                v = madd(b2, w5, v);
                v = madd(c0, w6, v);
                v = madd(c1, w7, v);
                v = madd(c2, w8, v);
                store(dst + x * c, activate(v, act));
                a0 = a1;
                a1 = a2;
                b0 = b1;
                b1 = b2;
                c0 = c1;
                c1 = c2;
            }
        } else {
            int step = stride * c;
            for (int x = 0; x < width; x++, p0 += step, p1 += step, p2 += step, dst += c) {
                vec v = madd(load(p0), w0, b);
                v = madd(load(p0 + c), w1, v);
                v = madd(load(p0 + 2 * c), w2, v);
                v = madd(load(p1), w3, v);
                v = madd(load(p1 + c), w4, v);
                v = madd(load(p1 + 2 * c), w5, v);
                v = madd(load(p2), w6, v);
                v = madd(load(p2 + c), w7, v);
                v = madd(load(p2 + 2 * c), w8, v);
                store(dst, activate(v, act));
            }
        }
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

static void dw5_interior_pixel(const op *a, int top, int left, float *dst) {
    int c = a->ci;
    int w = a->w * a->stride;
    int row_step = w * c;
    const float *base = a->x + (top * w + left) * c;
    const float *wt = a->weights;
    int i = 0;
    for (; i + 4 * V <= c; i += 4 * V) {
        vec v0 = load(a->bias + i);
        vec v1 = load(a->bias + i + V);
        vec v2 = load(a->bias + i + 2 * V);
        vec v3 = load(a->bias + i + 3 * V);
        for (int j = 0; j < 5; j++) {
            const float *px = base + j * row_step + i;
            const float *pw = wt + j * 5 * c + i;
            for (int k = 0; k < 5; k++, px += c, pw += c) {
                v0 = madd(load(px), load(pw), v0);
                v1 = madd(load(px + V), load(pw + V), v1);
                v2 = madd(load(px + 2 * V), load(pw + 2 * V), v2);
                v3 = madd(load(px + 3 * V), load(pw + 3 * V), v3);
            }
        }
        store(dst + i, activate(v0, SWISH));
        store(dst + i + V, activate(v1, SWISH));
        store(dst + i + 2 * V, activate(v2, SWISH));
        store(dst + i + 3 * V, activate(v3, SWISH));
    }
    for (; i < c; i += V) {
        vec v = load(a->bias + i);
        for (int j = 0; j < 5; j++) {
            const float *px = base + j * row_step + i;
            const float *pw = wt + j * 5 * c + i;
            for (int k = 0; k < 5; k++, px += c, pw += c)
                v = madd(load(px), load(pw), v);
        }
        store(dst + i, activate(v, SWISH));
    }
}

static void depth_pixel(const op *a, int top, int left, float *dst) {
    int c = a->ci;
    int s = a->stride;
    int k = a->k;
    int d = a->dilation;
    int w = a->w * s;
    int h = a->h * s;
    if (k == 5) {
        if (left >= 0 && top >= 0 && left + 4 < w && top + 4 < h)
            dw5_interior_pixel(a, top, left, dst);
        else
            dw5(a, top, left, dst);
        return;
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

static void depth_row(const op *a, int y) {
    int c = a->ci;
    int s = a->stride;
    int k = a->k;
    int d = a->dilation;
    int w = a->w * s;
    int h = a->h * s;
    int pad = k / 2 * d;
    float *dst = a->out + y * a->w * c;
    int top = y * s - pad;

    if (k == 3 && d == 1 && top >= 0 && top + 2 < h) {
        int x0 = 0;
        while (x0 < a->w && x0 * s - pad < 0) {
            depth_pixel(a, top, x0 * s - pad, dst + x0 * c);
            x0++;
        }
        int x1 = a->w;
        while (x1 > x0 && (x1 - 1) * s - pad + 2 >= w)
            x1--;
        if (x1 > x0) {
            const float *r = a->x + (top * w + x0 * s - pad) * c;
            dw3_row(r, r + w * c, r + 2 * w * c, a->weights, a->bias, dst + x0 * c, x1 - x0, s, c,
                    a->act);
        }
        for (int x = x1; x < a->w; x++)
            depth_pixel(a, top, x * s - pad, dst + x * c);
        return;
    }

    for (int x = 0; x < a->w; x++, dst += c)
        depth_pixel(a, top, x * s - pad, dst);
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
        } else if (a->type == DENSE && left >= 0 && top >= 0 && top + 2 < h &&
#if defined(BUBBLE_KERNEL_NEON)
                   left + 5 < w) {
            tile4(a->x + (top * w + left) * 16, 16, w * 16, 3, 48, a->weights, a->bias, dst, NULL,
                  16, RELU);
            x += 4;
#else
                   left + 7 < w) {
            for (int o = 0; o < 16; o += 2 * V) {
                tile(a->x + (top * w + left) * 16, 16, w * 16, 3, 48, a->weights + o, a->bias + o,
                     dst + o, NULL, 16, RELU, 1);
            }
            x += 6;
#endif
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
    int cs = c - ci;
    if ((unsigned)y >= (unsigned)a->h) {
        memset(row, 0, (w + 2) * c * sizeof(float));
        return;
    }
    memset(row, 0, c * sizeof(float));
    memset(row + (w + 1) * c, 0, c * sizeof(float));
    int yy = y == 0 || y == a->h - 1 ? y / 2 : y / 2 + (y % 2 ? 1 : -1);
    const float *r = a->x + (y / 2) * (w / 2) * ci;
    const float *s = a->x + yy * (w / 2) * ci;
    const float *skip = a->skip + y * w * cs;
    float *dst = row + c;
    const vec w75 = splat(.75f);
    const vec w25 = splat(.25f);

    /* Left edge (x = 0) */
    for (int i = 0; i < ci; i += V)
        store(dst + i, madd(load(r + i), w75, mul(load(s + i), w25)));
    for (int i = 0; i < cs; i += V)
        store(dst + ci + i, load(skip + i));
    dst += c;
    skip += cs;

    /* Interior pairs: x = 1..w-2 */
    for (int x = 1; x < w - 1; x += 2) {
        int ix = x / 2;
        const float *r0 = r + ix * ci;
        const float *r1 = r0 + ci;
        const float *s0 = s + ix * ci;
        const float *s1 = s0 + ci;
        float *dst1 = dst + c;
        /* x (odd): 0.75 * ix + 0.25 * (ix + 1)
           x + 1 (even): 0.75 * (ix + 1) + 0.25 * ix */
        for (int i = 0; i < ci; i += V) {
            vec vr0 = load(r0 + i), vr1 = load(r1 + i);
            vec vs0 = load(s0 + i), vs1 = load(s1 + i);
            vec u0 = madd(vr0, w75, mul(vr1, w25));
            vec v0 = madd(vs0, w75, mul(vs1, w25));
            vec u1 = madd(vr1, w75, mul(vr0, w25));
            vec v1 = madd(vs1, w75, mul(vs0, w25));
            store(dst + i, madd(u0, w75, mul(v0, w25)));
            store(dst1 + i, madd(u1, w75, mul(v1, w25)));
        }
        for (int i = 0; i < cs; i += V)
            store(dst + ci + i, load(skip + i));
        skip += cs;
        for (int i = 0; i < cs; i += V)
            store(dst1 + ci + i, load(skip + i));
        dst += 2 * c;
        skip += cs;
    }

    /* Right edge (x = w - 1) */
    int last = (w / 2 - 1) * ci;
    for (int i = 0; i < ci; i += V)
        store(dst + i, madd(load(r + last + i), w75, mul(load(s + last + i), w25)));
    for (int i = 0; i < cs; i += V)
        store(dst + ci + i, load(skip + i));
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
        dw3_row(r0, r1, r2, a->dw, a->db, dw, a->w, 1, c, RELU);
        point_row(a, dw, a->out + y * a->w * a->co, NULL, c);
        float *tmp = r0;
        r0 = r1;
        r1 = r2;
        r2 = tmp;
    }
}

static float head_filter(const float *g, int w, int h, int x, int y, const float *weights) {
    float v = weights[9];
    for (int j = -1; j <= 1; j++) {
        int yy = y + j;
        if ((unsigned)yy >= (unsigned)h)
            continue;
        for (int i = -1; i <= 1; i++) {
            int xx = x + i;
            if ((unsigned)xx < (unsigned)w)
                v += g[3 * (yy * w + xx)] * weights[(j + 1) * 3 + i + 1];
        }
    }
    return v;
}

static void head_proj_row(const op *a, int y) {
    int w = a->w;
    const float *weights = a->weights;
    const float *x = a->x + y * w * 8;
    float *out = a->out + y * w * 3;
    float b0 = weights[24], b1 = weights[25], b2 = weights[26];
    for (int p = 0; p < w; p++, x += 8, out += 3) {
        float s0 = b0, s1 = b1, s2 = b2;
        for (int i = 0; i < 8; i++) {
            float xi = x[i];
            s0 += xi * weights[i * 3];
            s1 += xi * weights[i * 3 + 1];
            s2 += xi * weights[i * 3 + 2];
        }
        out[0] = s0;
        out[1] = s1;
        out[2] = s2;
    }
}

static void gate_row(const op *a, int y) {
    int c = a->ci;
    int w = a->w;
    const float *g = a->weights;
    float *x = a->out + y * w * c;
    for (int p = 0; p < w; p++, x += c) {
        for (int i = 0; i < c; i += V)
            store(x + i, mul(load(x + i), load(g + i)));
    }
}

static void heads_row(const op *a, int y) {
    int w = a->w;
    int h = a->h;
    const float *feat = a->x;
    const float *g = a->skip;
    const float *boundary = a->weights;
    const float *tail = a->bias;
    const float *mask = a->dw;
    const float *conf = a->db;
    float *out = a->out;

    for (int x = 0; x < w; x++) {
        int i = y * w + x;
        float b = head_filter(g, w, h, x, y, boundary);
        float t = head_filter(g + 1, w, h, x, y, tail);
        float delta = t - b;
        float m = mask[16];
        float c = conf[16];
        const float *f = feat + 16 * i;
        for (int j = 0; j < 16; j++) {
            float fj = f[j];
            m += (fj + delta) * mask[j];
            c += fj * conf[j];
        }
        out[2 * i] = m;
        out[2 * i + 1] = c;
    }
}

void RUN(const op *a, int first, int end, float *buf) {
    if (a->type == DECODE) {
        decoder(a, first, end, buf);
        return;
    }
    if (a->type == HEAD_PROJ) {
        for (int y = first; y < end; y++)
            head_proj_row(a, y);
        return;
    }
    if (a->type == HEADS) {
        for (int y = first; y < end; y++)
            heads_row(a, y);
        return;
    }
    if (a->type == GATE) {
        for (int y = first; y < end; y++)
            gate_row(a, y);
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
