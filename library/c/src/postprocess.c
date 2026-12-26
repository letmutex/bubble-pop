#include "internal.h"

enum {
    MAX_TRACE = 2 * N,
    KEEP = 1 << 24,
};

typedef struct {
    int lo;
    int hi;
} segment;

typedef struct {
    float mask[N];
    uint8_t state[N];
    int queue[N];
    int path[MAX_TRACE];
    segment stack[MAX_TRACE];
    bubble_point points[MAX_TRACE];
    bubble_detection bubbles[N / 3];
} workspace;

_Static_assert(sizeof(workspace) <= (ARENA - 2 * HALF) * sizeof(float),
               "postprocess scratch overflow");

static inline float upsample(const float *p, int x, int y) {
    int i = (y / 2) * (W / 2) + x / 2;
    int dx = x == 0 || x == W - 1 ? 0 : (x % 2 ? 1 : -1);
    int dy = y == 0 || y == H - 1 ? 0 : (y % 2 ? W / 2 : -W / 2);
    float a = .75f * p[2 * i] + .25f * p[2 * (i + dx)];
    float b = .75f * p[2 * (i + dy)] + .25f * p[2 * (i + dy + dx)];
    return .75f * a + .25f * b;
}

static const int dx[] = {0, 1, 1, 1, 0, -1, -1, -1};
static const int dy[] = {-1, -1, 0, 1, 1, 1, 0, -1};

static int neighbor(int p, int d) {
    int x = p % W + dx[d];
    int y = p / W + dy[d];
    return (unsigned)x < W && (unsigned)y < H ? y * W + x : -1;
}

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
            next = neighbor(p, dir);
            if (next >= 0 && ws->state[next] == 2)
                break;
            next = -1;
        }
        if (next < 0 || (p == start && next == second))
            break;
        if (n == MAX_TRACE)
            return -1;
        ws->path[n++] = p;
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
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            int p = y * W + x;
            float m = upsample(logits, x, y);
            ws->mask[p] = m;
            ws->state[p] = m >= 0;
        }
    }

    float scale2 = box.scale * box.scale;
    float minimum = ceilf(60.f * scale2);
    int total = 0;
    int used = 0;

    for (int p = 0; p < N; p++) {
        if (ws->state[p] != 1)
            continue;
        int n = 1;
        ws->queue[0] = p;
        ws->state[p] = 2;
        double m = 0;
        double c = 0;
        for (int i = 0; i < n; i++) {
            int q = ws->queue[i];
            m += sigmoid(ws->mask[q]);
            c += sigmoid(upsample(logits + 1, q % W, q / W));
            for (int j = 0; j < 8; j++) {
                int next = neighbor(q, j);
                if (next >= 0 && ws->state[next] == 1) {
                    ws->state[next] = 2;
                    ws->queue[n++] = next;
                }
            }
        }

        float score = (float)((m + c) / (2 * n));
        if (n < minimum || score < threshold || n < 3)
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
