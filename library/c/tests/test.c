#include "common.h"
#include <string.h>

int main(int argc, char **argv) {
    CHECK(argc == 2 || argc == 5);
    size_t n;
    uint8_t *model = read_file(argv[1], &n);
    CHECK(!bubble_detector_create(model, n, 0));
    CHECK(!bubble_detector_create(model, n - 1, 1));
    model[n - 1] ^= 1;
    CHECK(!bubble_detector_create(model, n, 1));
    model[n - 1] ^= 1;

    bubble_detector *detector = bubble_detector_create(model, n, 2);
    CHECK(detector);
    free(model);

    bubble_result result;
    uint8_t img[3 * 32];
    memset(img, 255, sizeof img);
    CHECK(bubble_detector_detect(detector, img, 7, 3, 27, BUBBLE_FORMAT_RGBA8, &result) ==
          BUBBLE_DETECTOR_INVALID);
    CHECK(bubble_detector_detect(detector, img, 7, 3, SIZE_MAX, BUBBLE_FORMAT_RGBA8, &result) ==
          BUBBLE_DETECTOR_INVALID);
    CHECK(bubble_detector_detect(detector, img, 0, 3, 32, BUBBLE_FORMAT_GRAY8, &result) ==
          BUBBLE_DETECTOR_INVALID);
    for (int i = BUBBLE_FORMAT_GRAY8; i <= BUBBLE_FORMAT_BGRA8; i++) {
        CHECK(bubble_detector_detect(detector, img, 7, 3, 32, (bubble_format)i, &result) ==
              BUBBLE_DETECTOR_OK);
        CHECK(!result.count);
    }

    if (argc == 5) {
        int w = atoi(argv[3]);
        int h = atoi(argv[4]);
        uint8_t *pixels = read_file(argv[2], &n);
        CHECK(w > 0 && h > 0 && n == (size_t)w * h * 3);
        CHECK(bubble_detector_detect(detector, pixels, w, h, (size_t)w * 3, BUBBLE_FORMAT_RGB8,
                                     &result) == BUBBLE_DETECTOR_OK);
        CHECK(result.count > 0);
        printf("%u bubbles on %dx%d\n", result.count, w, h);
        for (uint32_t i = 0; i < result.count; i++) {
            const bubble_detection *b = result.bubbles + i;
            CHECK(b->point_count >= 3 && b->area_pixels >= 60);
            CHECK(b->confidence >= .60f && b->confidence <= 1);
            CHECK(b->mask_probability >= .5f && b->mask_probability <= 1);
            if (i)
                CHECK(b->confidence <= result.bubbles[i - 1].confidence);
            for (uint32_t j = 0; j < b->point_count; j++) {
                bubble_point p = b->points[j];
                CHECK(p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1);
            }
        }
        free(pixels);
    }

    bubble_detector_destroy(detector);
    bubble_detector_destroy(NULL);
    return 0;
}
