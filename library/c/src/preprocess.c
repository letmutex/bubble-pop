#include "internal.h"

typedef struct {
    int a;
    int b;
    float t;
} sample;

static sample mapping(int p, int src, int dst) {
    double pos = ((double)p + .5) * src / dst - .5;
    if (pos < 0)
        pos = 0;
    if (pos > src - 1)
        pos = src - 1;
    int i = (int)pos;
    sample s = {i, i < src - 1 ? i + 1 : i, (float)(pos - i)};
    return s;
}

static inline float gray(const uint8_t *p, bubble_format format) {
    if (format == BUBBLE_FORMAT_GRAY8)
        return (float)p[0];
    int r = format == BUBBLE_FORMAT_BGRA8 ? 2 : 0;
    return .299f * p[r] + .587f * p[1] + .114f * p[2 - r];
}

letterbox bubble_detector_prepare(float *dst, const uint8_t *src, int width, int height,
                                  size_t stride, bubble_format format) {
    float scale = fminf((float)W / width, (float)H / height);
    int rw = (int)fmaxf(1, roundf(width * scale));
    int rh = (int)fmaxf(1, roundf(height * scale));
    letterbox box = {(W - rw) / 2, (H - rh) / 2, rw, rh, scale};

    int resize = rw != width || rh != height;
    /* Without interpolation, an 8-bit gray sample has just 256 possible
       normalized values. Keep the same division order as the resize path. */
    float normalized[256];
    if (!resize && format == BUBBLE_FORMAT_GRAY8) {
        for (int i = 0; i < 256; i++)
            normalized[i] = (i / 255.f - .449f) / .226f;
    }
    sample xs[W];
    if (resize) {
        for (int i = 0; i < rw; i++)
            xs[i] = mapping(i, width, rw);
    }

    const size_t step = format == BUBBLE_FORMAT_GRAY8 ? 1 : format == BUBBLE_FORMAT_RGB8 ? 3 : 4;
    const float white = (1.f - .449f) / .226f;

    for (int y = 0; y < H; y++, dst += W) {
        if (y < box.top || y >= box.top + rh) {
            for (int x = 0; x < W; x++)
                dst[x] = white;
            continue;
        }
        for (int x = 0; x < box.left; x++)
            dst[x] = white;
        for (int x = box.left + rw; x < W; x++)
            dst[x] = white;

        if (!resize) {
            const uint8_t *row = src + stride * (y - box.top);
            if (format == BUBBLE_FORMAT_GRAY8) {
                for (int x = 0; x < rw; x++)
                    dst[x + box.left] = normalized[row[x]];
            } else {
                for (int x = 0; x < rw; x++)
                    dst[x + box.left] = (gray(row + step * x, format) / 255.f - .449f) / .226f;
            }
            continue;
        }
        sample sy = mapping(y - box.top, height, rh);
        const uint8_t *a = src + stride * sy.a;
        const uint8_t *b = src + stride * sy.b;
        for (int x = 0; x < rw; x++) {
            sample s = xs[x];
            float l = gray(a + step * s.a, format);
            float r = gray(a + step * s.b, format);
            float u = gray(b + step * s.a, format);
            float v = gray(b + step * s.b, format);
            float top = l + (r - l) * s.t;
            float bot = u + (v - u) * s.t;
            dst[x + box.left] = ((top + (bot - top) * sy.t) / 255.f - .449f) / .226f;
        }
    }
    return box;
}
