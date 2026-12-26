#include "internal.h"
#include <assert.h>

#ifdef BUBBLE_DETECTOR_NEON
#ifdef _MSC_VER
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

/* Consume export_c parameters in registration order, independent of execution order. */
typedef struct {
    bubble_detector *detector;
    const float *next;
} network;

static const float *take(network *net, int count) {
    const float *p = net->next;
    net->next += count;
    assert(net->next <= net->detector->params + PARAMS);
    return p;
}

static void conv(network *net, kind type, int scale, const float *x, float *out, int ci, int co,
                 int k, int stride, int dilation, activation act, const float *skip) {
    op a = {0};
    a.type = type;
    a.w = W / scale;
    a.h = H / scale;
    a.x = x;
    a.out = out;
    a.skip = skip;
    a.ci = ci;
    a.co = co;
    a.k = k;
    a.stride = stride;
    a.dilation = dilation;
    a.act = act;
    a.weights = take(net, k * k * co * (type == DEPTH ? 1 : ci));
    a.bias = take(net, co);
    bubble_net_execute(net->detector, &a);
}

static void point(network *net, int scale, const float *x, float *out, int ci, int co,
                  activation act, const float *residual) {
    conv(net, POINTWISE, scale, x, out, ci, co, 1, 1, 1, act, residual);
}

static void depth(network *net, int scale, const float *x, float *out, int c, int k, int stride,
                  int dilation, activation act) {
    conv(net, DEPTH, scale, x, out, c, c, k, stride, dilation, act, NULL);
}

static void average(const float *x, int pixels, int c, float *out) {
    /* Every channel count passed by squeeze and attention is a multiple of 8. */
    assert(c % 8 == 0);
    /* Chunking bounds accumulation error for large high-resolution maps. */
    double sum[576] = {0};
    float block[576];
    for (int i = 0; i < pixels; i += 256) {
        memset(block, 0, c * sizeof(float));
        for (int j = i; j < i + 256 && j < pixels; j++, x += c) {
#ifdef BUBBLE_DETECTOR_NEON
            for (int k = 0; k < c; k += 4)
                vst1q_f32(block + k, vaddq_f32(vld1q_f32(block + k), vld1q_f32(x + k)));
#else
            for (int k = 0; k < c; k++)
                block[k] += x[k];
#endif
        }
        for (int k = 0; k < c; k++)
            sum[k] += block[k];
    }
    for (int k = 0; k < c; k++)
        out[k] = (float)(sum[k] / pixels);
}

static void linear(const float *x, const float *weights, int ci, int co, float *out) {
    memcpy(out, weights + ci * co, co * sizeof(float));
    for (int i = 0; i < ci; i++) {
        for (int j = 0; j < co; j++)
            out[j] += x[i] * weights[i * co + j];
    }
}

static void gate_op(network *net, int scale, float *x, int c, const float *g) {
    op a = {0};
    a.type = GATE;
    a.w = W / scale;
    a.h = H / scale;
    a.ci = c;
    a.co = c;
    a.x = x;
    a.out = x;
    a.weights = g;
    bubble_net_execute(net->detector, &a);
}

static void squeeze(network *net, int scale, float *x, int pixels, int c, int hidden) {
    float avg[576];
    float mid[144];
    average(x, pixels, c, avg);
    linear(avg, take(net, (c + 1) * hidden), c, hidden, mid);
    for (int i = 0; i < hidden; i++) {
        if (mid[i] < 0)
            mid[i] = 0;
    }
    linear(mid, take(net, (hidden + 1) * c), hidden, c, avg);
    for (int i = 0; i < c; i++)
        avg[i] = fminf(1, fmaxf(0, (avg[i] + 3) * (1.0f / 6)));
    gate_op(net, scale, x, c, avg);
}

static void attention(network *net, float *x) {
    float avg[18] = {0};
    float g[16];
    const float *w = take(net, 3);
    average(x, HALF, 16, avg + 1);
    for (int i = 0; i < 16; i++)
        g[i] = sigmoid(avg[i] * w[0] + avg[i + 1] * w[1] + avg[i + 2] * w[2]);
    gate_op(net, 2, x, 16, g);
}

typedef struct {
    int expansion;
    int output;
    int k;
    int stride;
    int squeeze;
} block;

static const block encoder[] = {
    {16, 16, 3, 2, 8},   {72, 24, 3, 2, 0},    {88, 24, 3, 1, 0},    {96, 40, 5, 2, 24},
    {240, 40, 5, 1, 64}, {240, 40, 5, 1, 64},  {120, 48, 5, 1, 32},  {144, 48, 5, 1, 40},
    {288, 96, 5, 2, 72}, {576, 96, 5, 1, 144}, {576, 96, 5, 1, 144},
};

/* Stream the depthwise result to the pointwise kernel through one worker
   row. With a skip input, resize and concatenate into rolling rows first. */
static void separable(network *net, int scale, const float *x, const float *skip, float *out,
                      int ci, int cs, int co) {
    op a = {0};
    a.type = skip ? DECODE : SEPARABLE;
    a.w = W / scale;
    a.h = H / scale;
    a.ci = ci;
    a.co = co;
    a.k = 3;
    a.stride = a.dilation = 1;
    a.fused = ci + cs;
    a.x = x;
    a.skip = skip;
    a.out = out;
    a.act = RELU;
    a.dw = take(net, 9 * a.fused);
    a.db = take(net, a.fused);
    a.weights = take(net, a.fused * co);
    a.bias = take(net, co);
    bubble_net_execute(net->detector, &a);
}

static void decode(network *net, int scale, const float *x, const float *skip, float *tmp,
                   float *out, int ci, int cs, int co) {
    separable(net, scale, x, skip, tmp, ci, cs, co);
    separable(net, scale, tmp, NULL, out, co, 0, co);
}

static void heads(network *net, float *feat, float *arena) {
    const float *mask = take(net, 17);
    const float *conf = take(net, 17);
    float *g = arena + HALF * 2;
    op p = {0};
    p.type = HEAD_PROJ;
    p.w = W / 2;
    p.h = H / 2;
    p.x = feat;
    p.out = g;
    p.ci = 16;
    p.co = 8;
    p.act = RELU;
    p.weights = take(net, 16 * 8);
    p.bias = take(net, 8);
    p.projection = take(net, 8 * 3 + 3);
    const float *tail = take(net, 10);
    const float *boundary = take(net, 10);
    bubble_net_execute(net->detector, &p);

    /* Keep the projection after the two interleaved logits until all rows finish. */
    op a = {0};
    a.type = HEADS;
    a.w = W / 2;
    a.h = H / 2;
    a.x = feat;
    a.skip = g;
    a.out = arena;
    a.weights = boundary;
    a.bias = tail;
    a.dw = mask;
    a.db = conf;
    bubble_net_execute(net->detector, &a);
}

void bubble_net_forward(bubble_detector *detector) {
    network net = {detector, detector->params};
    float *a = detector->arena;
    float *b = a + HALF * 24;
    float *s1 = b + HALF * 24;
    float *s2 = s1 + HALF * 16;
    float *s3 = s2 + N / 16 * 16;
    float *s4 = s3 + N / 64 * 24;
    float *res = s4 + N / 256 * 48;

    conv(&net, STEM, 2, a, s1, 1, 16, 3, 2, 1, SWISH, NULL);

    float *x = s1;
    int scale = 2;
    int ci = 16;
    for (int i = 0; i < 11; i++) {
        block l = encoder[i];
        activation act = i < 3 ? RELU : SWISH;
        if (i)
            point(&net, scale, x, b, ci, l.expansion, act, NULL);
        scale *= l.stride;
        depth(&net, scale, i ? b : x, a, l.expansion, l.k, l.stride, 1, act);
        if (l.squeeze)
            squeeze(&net, scale, a, N / (scale * scale), l.expansion, l.squeeze);
        float *dst = i == 0 ? s2 : i == 2 ? s3 : i == 7 ? s4 : res;
        point(&net, scale, a, dst, l.expansion, l.output, LINEAR,
              l.stride == 1 && ci == l.output ? x : NULL);
        ci = l.output;
        x = dst;
    }

    depth(&net, 32, res, a, 96, 3, 1, 2, RELU);
    point(&net, 32, a, b, 96, 120, RELU, NULL);
    depth(&net, 32, b, a, 120, 3, 1, 1, RELU);
    point(&net, 32, a, res, 120, 96, RELU, res);

    /* After the first streamed pair, each decoder may overwrite its input. */
    decode(&net, 16, res, s4, a, b, 96, 48, 64);
    decode(&net, 8, b, s3, a, b, 64, 24, 48);
    decode(&net, 4, b, s2, a, b, 48, 16, 32);
    decode(&net, 2, b, s1, a, b, 32, 16, 24);
    separable(&net, 2, b, NULL, a, 24, 0, 16);
    conv(&net, DENSE, 2, a, b, 16, 16, 3, 1, 1, RELU, NULL);
    attention(&net, b);
    heads(&net, b, a);
    assert(net.next == detector->params + PARAMS);
}
