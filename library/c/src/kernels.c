/* The fixed-shape kernels share one source. Compile AVX separately so the
   dispatch and portable objects remain safe on CPUs without AVX. */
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

/* All pointwise channel counts are multiples of eight and row widths
   are multiples of twelve. Residual additions may update res in place. */
#if defined(BUBBLE_KERNEL_NEON)
/* Specialize for two or four output vectors. Keeping groups constant lets
   the compiler keep the sums in registers and unroll the channel loops. */
#ifdef _MSC_VER
#define TILE_INLINE __forceinline
#else
#define TILE_INLINE inline __attribute__((always_inline))
#endif
static TILE_INLINE void tile4(const float *restrict x, int pixel_stride, int row_stride, int rows,
                              int length, const float *restrict weights, const float *restrict bias,
                              float *out, const float *res, int co, activation act, int groups) {
    enum { pixels = 4, max_groups = 4 };
    vec sum[pixels][max_groups];
    for (int p = 0; p < pixels; p++)
        for (int g = 0; g < groups; g++)
            sum[p][g] = load(bias + g * V);

    for (int j = 0; j < rows; j++) {
        const float *r = x + j * row_stride;
        for (int k = 0; k < length; k += V) {
            vec input[pixels];
            for (int p = 0; p < pixels; p++)
                input[p] = load(r + p * pixel_stride + k);
#define LANE(lane)                                                                                 \
    do {                                                                                           \
        for (int p = 0; p < pixels; p++)                                                           \
            for (int g = 0; g < groups; g++)                                                       \
                sum[p][g] = vfmaq_laneq_f32(sum[p][g], load(weights + g * V), input[p], lane);     \
        weights += co;                                                                             \
    } while (0)
            LANE(0);
            LANE(1);
            LANE(2);
            LANE(3);
#undef LANE
        }
    }

    if (act != LINEAR)
        for (int p = 0; p < pixels; p++)
            for (int g = 0; g < groups; g++)
                sum[p][g] = activate(sum[p][g], act);
    if (res)
        for (int p = 0; p < pixels; p++)
            for (int g = 0; g < groups; g++)
                sum[p][g] = add(sum[p][g], load(res + p * co + g * V));
    for (int p = 0; p < pixels; p++)
        for (int g = 0; g < groups; g++)
            store(out + p * co + g * V, sum[p][g]);
}
#undef TILE_INLINE
#elif defined(BUBBLE_KERNEL_AVX)
static inline void tile(const float *restrict x, int pixel_stride, int row_stride, int rows,
                        int length, const float *restrict weights, const float *restrict bias,
                        float *out, const float *res, int co, activation act, int pair) {
    vec a0 = load(bias), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
    vec b0 = pair ? load(bias + V) : a0, b1 = b0, b2 = b0, b3 = b0, b4 = b0, b5 = b0;
    for (int j = 0; j < rows; j++) {
        const float *r = x + j * row_stride;
        int k = 0;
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
#else
/* Keep the portable inner loop contiguous and independent across outputs
   so compilers can vectorize it without changing the reduction order. */
static void tile8(const float *x, int pixel_stride, int row_stride, int rows, int length,
                  const float *weights, const float *bias, float *out, const float *res,
                  int co, activation act) {
    float sums[4][8];
    for (int p = 0; p < 4; p++)
        memcpy(sums[p], bias, sizeof sums[p]);
    for (int j = 0; j < rows; j++) {
        const float *r = x + j * row_stride;
        for (int k = 0; k < length; k++, weights += co) {
            for (int p = 0; p < 4; p++) {
                float v = r[p * pixel_stride + k];
                for (int i = 0; i < 8; i++)
                    sums[p][i] += v * weights[i];
            }
        }
    }
    for (int p = 0; p < 4; p++) {
        for (int i = 0; i < 8; i++) {
            int off = p * co + i;
            float v = activate(sums[p][i], act);
            out[off] = res ? v + res[off] : v;
        }
    }
}
#endif

static inline void point_row(const op *a, const float *x, float *out, const float *res, int ci) {
    int co = a->co;
#if defined(BUBBLE_KERNEL_AVX)
    const int pixels = 6;
#else
    const int pixels = 4;
#endif
    for (int p = 0; p < a->w; p += pixels) {
        int o = 0;
#if defined(BUBBLE_KERNEL_AVX)
        for (; o + 16 <= co; o += 16)
            tile(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o, res ? res + o : NULL,
                 co, a->act, 1);
        if (o < co)
            tile(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o, res ? res + o : NULL,
                 co, a->act, 0);
#elif defined(BUBBLE_KERNEL_NEON)
        for (; o + 16 <= co; o += 16)
            tile4(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o, res ? res + o : NULL,
                  co, a->act, 4);
        if (o < co)
            tile4(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o, res ? res + o : NULL,
                  co, a->act, 2);
#else
        for (; o < co; o += 8)
            tile8(x, ci, 0, 1, ci, a->weights + o, a->bias + o, out + o, res ? res + o : NULL,
                  co, a->act);
#endif
        x += pixels * ci;
        out += pixels * co;
        if (res)
            res += pixels * co;
    }
}

#if defined(BUBBLE_KERNEL_NEON)
/* For stride one, each input vector feeds up to three neighboring outputs. */
static void dw3_unit(const float *const rows[3], const float *weights, const float *bias,
                     float *restrict dst, int width, int c) {
    enum { pixels = 8 };
    for (int x = 0; x < width; x += pixels) {
        if (x + pixels > width)
            x = width - pixels;
        for (int i = 0; i < c; i += V) {
            vec v[pixels];
            for (int n = 0; n < pixels; n++)
                v[n] = load(bias + i);
            for (int j = 0; j < 3; j++) {
                const float *p = rows[j] + x * c + i;
                const float *f = weights + j * 3 * c + i;
                vec w0 = load(f), w1 = load(f + c), w2 = load(f + 2 * c);
                for (int n = 0; n < pixels; n++) {
                    v[n] = madd(load(p + n * c), w0, v[n]);
                    v[n] = madd(load(p + (n + 1) * c), w1, v[n]);
                    v[n] = madd(load(p + (n + 2) * c), w2, v[n]);
                }
            }
            for (int n = 0; n < pixels; n++)
                store(dst + (x + n) * c + i, activate(v[n], RELU));
        }
    }
}
#endif

/* Traverse channels together so wide rows are read in cache-line order. */
static void dw3_row(const float *r0, const float *r1, const float *r2,
                    const float *weights, const float *bias, float *restrict dst,
                    int width, int stride, int c) {
    const float *rows[] = {r0, r1, r2};
#if defined(BUBBLE_KERNEL_NEON)
    if (stride == 1 && width >= 8) {
        dw3_unit(rows, weights, bias, dst, width, c);
        return;
    }
#endif
    const int step = stride * c;
    /* Every interior is at least four pixels wide. Overlap the last tile
       by at most three pixels to keep the border out of the hot loop. */
    for (int x = 0; x < width; x += 4) {
        if (x + 4 > width)
            x = width - 4;
        for (int i = 0; i < c; i += V) {
            vec a = load(bias + i), b = a, d = a, e = a;
            for (int j = 0; j < 3; j++) {
                const float *p = rows[j] + x * step + i;
                const float *w = weights + j * 3 * c + i;
                for (int k = 0; k < 3; k++) {
                    vec f = load(w + k * c);
                    const float *q = p + k * c;
                    a = madd(load(q), f, a);
                    b = madd(load(q + step), f, b);
                    d = madd(load(q + 2 * step), f, d);
                    e = madd(load(q + 3 * step), f, e);
                }
            }
            float *out = dst + x * c + i;
            store(out, activate(a, RELU));
            store(out + c, activate(b, RELU));
            store(out + 2 * c, activate(d, RELU));
            store(out + 3 * c, activate(e, RELU));
        }
    }
}

/* Hoist border checks out of the channel loop. Four independent groups
   let the 25 taps overlap without spilling a full image to a pad buffer. */
static void depth_pixel(const op *a, int top, int left, float *dst) {
    int c = a->ci;
    int w = a->w * a->stride;
    int h = a->h * a->stride;
    const float *pixel[25];
    const float *weight[25];
    int count = 0;
    for (int j = 0; j < a->k; j++) {
        for (int k = 0; k < a->k; k++) {
            int y = top + j * a->dilation;
            int x = left + k * a->dilation;
            if ((unsigned)y < (unsigned)h && (unsigned)x < (unsigned)w) {
                pixel[count] = a->x + (y * w + x) * c;
                weight[count++] = a->weights + (j * a->k + k) * c;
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
        store(dst + i, activate(v0, a->act));
        store(dst + i + V, activate(v1, a->act));
        store(dst + i + 2 * V, activate(v2, a->act));
        store(dst + i + 3 * V, activate(v3, a->act));
    }
    for (; i < c; i += V) {
        vec v = load(a->bias + i);
        for (int j = 0; j < count; j++)
            v = madd(load(pixel[j] + i), load(weight[j] + i), v);
        store(dst + i, activate(v, a->act));
    }
}

#if defined(BUBBLE_KERNEL_NEON)
/* Share each tap across four neighboring pixels, processing two NEON
   vectors per pixel. All 5x5 layers use SWISH and a multiple of 8 channels. */
static void dw5_row(const op *a, int top, float *dst) {
    int c = a->ci;
    int w = a->w;
    for (int x = 0; x < 2; x++) {
        int last = a->w - 1 - x;
        depth_pixel(a, top, x - 2, dst + x * c);
        depth_pixel(a, top, last - 2, dst + last * c);
    }

    /* The two-pixel border leaves a multiple of four interior outputs. */
    for (int x = 2; x < w - 2; x += 4) {
        const float *base = a->x + (top * w + x - 2) * c;
        for (int i = 0; i < c; i += 2 * V) {
            vec lo[4], hi[4];
            for (int n = 0; n < 4; n++) {
                lo[n] = load(a->bias + i);
                hi[n] = load(a->bias + i + V);
            }
            for (int j = 0; j < 5; j++) {
                const float *p = base + j * w * c + i;
                const float *f = a->weights + j * 5 * c + i;
                for (int k = 0; k < 5; k++) {
                    vec u = load(f + k * c), v = load(f + k * c + V);
                    for (int n = 0; n < 4; n++) {
                        const float *q = p + (k + n) * c;
                        lo[n] = madd(load(q), u, lo[n]);
                        hi[n] = madd(load(q + V), v, hi[n]);
                    }
                }
            }
            for (int n = 0; n < 4; n++) {
                float *out = dst + (x + n) * c + i;
                store(out, activate(lo[n], SWISH));
                store(out + V, activate(hi[n], SWISH));
            }
        }
    }
}
#endif

static void depth_row(const op *a, int y, float *dst) {
    int c = a->ci;
    int s = a->stride;
    int k = a->k;
    int d = a->dilation;
    int w = a->w * s;
    int h = a->h * s;
    int pad = k / 2 * d;
    int top = y * s - pad;

#if defined(BUBBLE_KERNEL_NEON)
    if (k == 5 && s == 1 && d == 1 && a->act == SWISH && top >= 0 && top + 4 < h) {
        dw5_row(a, top, dst);
        return;
    }
#endif
    if (k == 3 && d == 1 && a->act == RELU && top >= 0 && top + 2 < h) {
        int x0 = 0;
        while (x0 < a->w && x0 * s - pad < 0) {
            depth_pixel(a, top, x0 * s - pad, dst + x0 * c);
            x0++;
        }
        int x1 = a->w;
        while (x1 > x0 && (x1 - 1) * s - pad + 2 >= w)
            x1--;
        if (x1 - x0 >= 4) {
            const float *r = a->x + (top * w + x0 * s - pad) * c;
            dw3_row(r, r + w * c, r + 2 * w * c, a->weights, a->bias, dst + x0 * c, x1 - x0, s, c);
            x0 = x1;
        }
        for (int x = x0; x < a->w; x++)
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
                store(dst + o, activate(v, a->act));
            }
            x++;
        } else if (a->type == DENSE && left >= 0 && top >= 0 && top + 2 < h &&
#if defined(BUBBLE_KERNEL_AVX)
                   left + 7 < w) {
            tile(a->x + (top * w + left) * 16, 16, w * 16, 3, 48, a->weights, a->bias,
                 dst, NULL, 16, RELU, 1);
            x += 6;
#else
                   left + 5 < w) {
#if defined(BUBBLE_KERNEL_NEON)
            tile4(a->x + (top * w + left) * 16, 16, w * 16, 3, 48, a->weights, a->bias, dst, NULL,
                  16, RELU, 4);
#else
            for (int o = 0; o < 16; o += 8)
                tile8(a->x + (top * w + left) * 16, 16, w * 16, 3, 48, a->weights + o,
                      a->bias + o, dst + o, NULL, 16, RELU);
#endif
            x += 4;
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
        dw3_row(r0, r1, r2, a->dw, a->db, dw, a->w, 1, c);
        point_row(a, dw, a->out + y * a->w * a->co, NULL, c);
        float *tmp = r0;
        r0 = r1;
        r1 = r2;
        r2 = tmp;
    }
}

/* Project the eight-channel row immediately. Only boundary and tail
   feed the mask correction, so leave the third model output unevaluated. */
static void head_proj_row(const op *a, int y, float *buf) {
    int w = a->w;
    point_row(a, a->x + y * w * a->ci, buf, NULL, a->ci);
    const float *weights = a->projection;
    float *out = a->out + y * w * 2;
    for (int p = 0; p < w; p++, buf += 8, out += 2) {
        float s0 = weights[24], s1 = weights[25];
        for (int i = 0; i < 8; i++) {
            s0 += buf[i] * weights[i * 3];
            s1 += buf[i] * weights[i * 3 + 1];
        }
        out[0] = s0;
        out[1] = s1;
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
        float b = boundary[9], t = tail[9];
        for (int j = -1; j <= 1; j++) {
            int yy = y + j;
            if ((unsigned)yy >= (unsigned)h)
                continue;
            for (int k = -1; k <= 1; k++) {
                int xx = x + k;
                if ((unsigned)xx < (unsigned)w) {
                    int tap = (j + 1) * 3 + k + 1;
                    const float *p = g + 2 * (yy * w + xx);
                    b += p[0] * boundary[tap];
                    t += p[1] * tail[tap];
                }
            }
        }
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
    if (a->type == SEPARABLE) {
        op depth = *a;
        depth.weights = a->dw;
        depth.bias = a->db;
        for (int y = first; y < end; y++) {
            depth_row(&depth, y, buf);
            point_row(a, buf, a->out + y * a->w * a->co, NULL, a->ci);
        }
        return;
    }
    if (a->type == HEAD_PROJ) {
        for (int y = first; y < end; y++)
            head_proj_row(a, y, buf);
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
            depth_row(a, y, a->out + y * a->w * a->ci);
        } else {
            spatial_row(a, y);
        }
    }
}
