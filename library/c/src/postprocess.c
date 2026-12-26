#include "internal.h"

enum {
    PITCH = W + 2,
    PADDED = PITCH * (H + 2),
    MAX_TRACE = 2 * N,
    KEEP = 1 << 24,
};

typedef struct {
    int lo;
    int hi;
} segment;

typedef struct {
    uint8_t state[PADDED];
    int queue[N];
    int path[MAX_TRACE];
    segment stack[MAX_TRACE];
    bubble_point points[MAX_TRACE];
    bubble_detection bubbles[N / 3];
} workspace;

_Static_assert(sizeof(workspace) <= (ARENA - 2 * HALF) * sizeof(float),
               "postprocess scratch overflow");

static inline float interpolate(float p, float q, float r, float s) {
    float a = .75f * p + .25f * q;
    float b = .75f * r + .25f * s;
    return .75f * a + .25f * b;
}

static inline float upsample(const float *p, int x, int y) {
    int i = (y / 2) * (W / 2) + x / 2;
    int dx = x == 0 || x == W - 1 ? 0 : (x % 2 ? 1 : -1);
    int dy = y == 0 || y == H - 1 ? 0 : (y % 2 ? W / 2 : -W / 2);
    return interpolate(p[2 * i], p[2 * (i + dx)], p[2 * (i + dy)], p[2 * (i + dy + dx)]);
}

/* A zero border lets both flood fill and tracing use fixed offsets. */
static const int offset[] = {-PITCH, 1 - PITCH, 1, PITCH + 1, PITCH, PITCH - 1, -1, -PITCH - 1};

/* Moore trace, stopping on the first repeated directed edge. This also
   terminates on one-pixel tails that return with a different backtrack. */
static int trace(workspace *ws, int start) {
    int p = start;
    int back = 6;
    int second = -1;
    int n = 0;
    for (;;) {
        int next = -1;
        int dir = 0;
        for (int step = 1; step <= 8; step++) {
            dir = (back + step) & 7;
            next = p + offset[dir];
            if (ws->state[next] == 2)
                break;
            next = -1;
        }
        if (next < 0 || (p == start && next == second))
            break;
        if (n == MAX_TRACE)
            return -1;
        /* The simplifier works in unpadded image coordinates. */
        ws->path[n++] = (p / PITCH - 1) * W + (p % PITCH - 1);
        if (second < 0)
            second = next;
        back = (dir + 6 - (dir & 1)) & 7;
        p = next;
    }
    return n;
}

static float distance2(int p, int a, int b) {
    a &= ~KEEP;
    b &= ~KEEP;
    p &= ~KEEP;
    float x = p % W - a % W;
    float y = p / W - a / W;
    float u = b % W - a % W;
    float v = b / W - a / W;
    float d = u * u + v * v;
    float t = x * v - y * u;
    return d ? t * t / d : x * x + y * y;
}

/* Iterative Ramer-Douglas-Peucker, 1 model pixel tolerance. */
static int simplify(workspace *ws, int n) {
    int *path = ws->path;
    if (n <= 4)
        return n;
    int split = 1;
    int sp = 0;
    float best = 0;
    for (int i = 1; i < n; i++) {
        float d = distance2(path[i], path[0], path[0]);
        if (d > best) {
            best = d;
            split = i;
        }
    }
    path[0] |= KEEP;
    path[n - 1] |= KEEP;
    path[split] |= KEEP;
    ws->stack[sp++] = (segment){0, split};
    ws->stack[sp++] = (segment){split, n - 1};
    int count = split == n - 1 ? 2 : 3;
    while (sp) {
        segment s = ws->stack[--sp];
        best = 1;
        int mid = 0;
        for (int i = s.lo + 1; i < s.hi; i++) {
            float d = distance2(path[i], path[s.lo], path[s.hi]);
            if (d > best) {
                mid = i;
                best = d;
            }
        }
        if (mid) {
            path[mid] |= KEEP;
            count++;
            ws->stack[sp++] = (segment){s.lo, mid};
            ws->stack[sp++] = (segment){mid, s.hi};
        }
    }
    int step = count > 512 ? (count + 511) / 512 : 1;
    int len = 0;
    int k = 0;
    for (int i = 0; i < n; i++) {
        if ((count < 3 || (path[i] & KEEP)) && k++ % step == 0)
            path[len++] = path[i] & ~KEEP;
    }
    return len;
}

/* In-place heapsort, including large result sets without libc qsort scratch. */
static void sift(bubble_detection *b, int i, int n) {
    while (2 * i + 1 < n) {
        int j = 2 * i + 1;
        if (j + 1 < n && b[j + 1].confidence < b[j].confidence)
            j++;
        if (b[i].confidence <= b[j].confidence)
            break;
        bubble_detection temp = b[i];
        b[i] = b[j];
        b[j] = temp;
        i = j;
    }
}

static float normalized(int x, int offset, int size) {
    return fminf(1, fmaxf(0, ((float)(x - offset) + .5f) / size));
}

int bubble_detector_extract(float *logits, letterbox box, float threshold, bubble_result *result) {
    workspace *ws = (workspace *)(logits + 2 * HALF);
    memset(ws->state, 0, PITCH);
    memset(ws->state + (H + 1) * PITCH, 0, PITCH);
    for (int y = 0; y < H; y++) {
        /* Adjacent odd/even outputs interpolate the same four input pixels. */
        int dy = y == 0 || y == H - 1 ? 0 : (y % 2 ? 1 : -1);
        const float *a = logits + (y / 2) * W;
        const float *b = a + dy * W;
        int start = (y + 1) * PITCH + 1;
        uint8_t *state = ws->state + start;
        state[-1] = state[W] = 0;
        state[0] = upsample(logits, 0, y) >= 0;
        state[W - 1] = upsample(logits, W - 1, y) >= 0;
        for (int x = 1; x < W - 1; x += 2) {
            float p = a[x - 1], q = a[x + 1], r = b[x - 1], s = b[x + 1];
            state[x] = interpolate(p, q, r, s) >= 0;
            state[x + 1] = interpolate(q, p, s, r) >= 0;
        }
    }

    float scale2 = box.scale * box.scale;
    float minimum = ceilf(60.f * scale2);
    int total = 0;
    int used = 0;

    for (int p = PITCH + 1; p < PADDED - PITCH - 1; p++) {
        if (ws->state[p] != 1)
            continue;
        int n = 1;
        ws->queue[0] = p;
        ws->state[p] = 2;
        for (int i = 0; i < n; i++) {
            int q = ws->queue[i];
            for (int j = 0; j < 8; j++) {
                int next = q + offset[j];
                if (ws->state[next] == 1) {
                    ws->state[next] = 2;
                    ws->queue[n++] = next;
                }
            }
        }

        /* Only score large enough components. Recomputing foreground logits
           avoids writing and rereading a full-resolution float mask. */
        if (n < minimum || n < 3)
            continue;
        double m = 0, c = 0;
        for (int i = 0; i < n; i++) {
            int q = ws->queue[i];
            int x = q % PITCH - 1, y = q / PITCH - 1;
            m += sigmoid(upsample(logits, x, y));
            c += sigmoid(upsample(logits + 1, x, y));
        }
        float score = (float)((m + c) / (2 * n));
        if (score < threshold)
            continue;

        int len = trace(ws, p);
        if (len < 0)
            return BUBBLE_DETECTOR_CAPACITY;
        len = simplify(ws, len);
        if (len < 3)
            continue;
        if (len > MAX_TRACE - used || total >= N / 3)
            return BUBBLE_DETECTOR_CAPACITY;

        bubble_detection *b = ws->bubbles + total++;
        b->points = ws->points + used;
        b->point_count = len;
        b->confidence = score;
        b->mask_probability = (float)(m / n);
        b->area_pixels = (uint32_t)fmin(UINT32_MAX, round((double)n / scale2));
        for (int i = 0; i < len; i++) {
            int q = ws->path[i];
            ws->points[used++] = (bubble_point){normalized(q % W, box.left, box.w),
                                                normalized(q / W, box.top, box.h)};
        }
    }

    bubble_detection *b = ws->bubbles;
    for (int i = total / 2 - 1; i >= 0; i--)
        sift(b, i, total);
    for (int i = total - 1; i > 0; i--) {
        bubble_detection tmp = b[0];
        b[0] = b[i];
        b[i] = tmp;
        sift(b, 0, i);
    }

    result->count = total;
    result->bubbles = b;
    return BUBBLE_DETECTOR_OK;
}
