#include "common.h"
#include "internal.h"

static void rectangle(float *p, int x, int y, int w, int h, float confidence) {
    for (int j = y; j < y + h; j++) {
        for (int i = x; i < x + w; i++) {
            int k = 2 * (j * W / 2 + i);
            p[k] = 8;
            p[k + 1] = confidence;
        }
    }
}

int main(void) {
    float *p = malloc(ARENA * sizeof(float));
    CHECK(p);

    /* Exercise all 256 gray values, padded source rows and letterboxing. */
    uint8_t gray[2][W + 7] = {0};
    for (int x = 0; x < W; x++) {
        gray[0][x] = (uint8_t)x;
        gray[1][x] = (uint8_t)(255 - x);
    }
    letterbox native = bubble_detector_prepare(p, &gray[0][0], W, 2, sizeof gray[0],
                                              BUBBLE_FORMAT_GRAY8);
    CHECK(native.top == H / 2 - 1 && native.w == W && native.h == 2);
    CHECK(p[0] == (1.f - .449f) / .226f);
    for (int y = 0; y < 2; y++)
        for (int x = 0; x < W; x++)
            CHECK(p[(native.top + y) * W + x] == (gray[y][x] / 255.f - .449f) / .226f);

    for (int i = 0; i < HALF * 2; i++)
        p[i] = -8;
    rectangle(p, 0, 0, 10, 10, 1);
    rectangle(p, 20, 20, 10, 10, 8);
    rectangle(p, 30, 30, 10, 10, 8);  /* diagonal touching */
    rectangle(p, 70, 70, 10, 10, -8); /* reject low score */
    rectangle(p, 100, 100, 2, 2, 8);  /* reject small area */

    bubble_result result;
    letterbox box = {0, 0, W, H, 1};
    CHECK(bubble_detector_extract(p, box, .60f, &result) == BUBBLE_DETECTOR_OK);
    CHECK(result.count == 2 && result.bubbles[0].confidence > result.bubbles[1].confidence);
    CHECK(result.bubbles[0].area_pixels == 800 && result.bubbles[1].area_pixels == 400);
    CHECK(result.bubbles[0].point_count >= 6 && result.bubbles[1].point_count >= 4);
    CHECK(bubble_detector_extract(p, box, .90f, &result) == BUBBLE_DETECTOR_OK &&
          result.count == 1);
    CHECK(bubble_detector_extract(p, box, .40f, &result) == BUBBLE_DETECTOR_OK &&
          result.count == 3);

    rectangle(p, 0, 0, W / 2, H / 2, 8);
    CHECK(bubble_detector_extract(p, box, .60f, &result) == BUBBLE_DETECTOR_OK &&
          result.count == 1);
    CHECK(result.bubbles[0].area_pixels == N);

    /* A foreground component touching all four edges fills the queue. */
    for (int i = 0; i < HALF; i++)
        p[2 * i] = p[2 * i + 1] = (float)(i % 17) * .125f;
    CHECK(bubble_detector_extract(p, box, .60f, &result) == BUBBLE_DETECTOR_OK);
    CHECK(result.count == 1 && result.bubbles[0].area_pixels == N);
    CHECK(result.bubbles[0].confidence == result.bubbles[0].mask_probability);

    /* Opposite edges remain disconnected even at consecutive row offsets. */
    for (int i = 0; i < HALF * 2; i++)
        p[i] = -8;
    rectangle(p, 0, H / 2 - 8, 8, 8, 8);
    rectangle(p, W / 2 - 8, H / 2 - 8, 8, 8, 8);
    CHECK(bubble_detector_extract(p, box, .60f, &result) == BUBBLE_DETECTOR_OK);
    CHECK(result.count == 2);
    CHECK(result.bubbles[0].area_pixels == 256 && result.bubbles[1].area_pixels == 256);

    free(p);
    return 0;
}
