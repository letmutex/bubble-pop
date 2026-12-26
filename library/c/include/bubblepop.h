#ifndef BUBBLEPOP_H
#define BUBBLEPOP_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(BUBBLE_DETECTOR_SHARED)
#ifdef BUBBLE_DETECTOR_BUILD
#define BUBBLE_DETECTOR_API __declspec(dllexport)
#else
#define BUBBLE_DETECTOR_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define BUBBLE_DETECTOR_API __attribute__((visibility("default")))
#else
#define BUBBLE_DETECTOR_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bubble_detector bubble_detector;

typedef enum {
    BUBBLE_FORMAT_GRAY8,
    BUBBLE_FORMAT_RGB8,
    BUBBLE_FORMAT_RGBA8,
    BUBBLE_FORMAT_BGRA8,
} bubble_format;

typedef struct {
    float x;
    float y;
} bubble_point;

typedef struct {
    const bubble_point *points; /* normalized to original image, implicitly closed */
    uint32_t point_count;
    float confidence;
    float mask_probability;
    uint32_t area_pixels;
} bubble_detection;

typedef struct {
    const bubble_detection *bubbles; /* descending confidence */
    uint32_t count;
} bubble_result;

typedef enum {
    BUBBLE_DETECTOR_OK = 0,
    BUBBLE_DETECTOR_INVALID = -1,
    BUBBLE_DETECTOR_CAPACITY = -2,
} bubble_detector_status;

/* Copies BubblePop model bytes. threads includes the caller (1..16).
   Returns NULL on invalid input or initialization failure. */
BUBBLE_DETECTOR_API bubble_detector *bubble_detector_create(const void *weights, size_t size,
                                                            int threads);

/* Use one detector per concurrent caller. Input is top-down, with stride in
   bytes and at least (height - 1) * stride + width * bytes_per_pixel readable bytes.
   Alpha is ignored. Result storage expires on next call or destruction. */
BUBBLE_DETECTOR_API int bubble_detector_detect(bubble_detector *detector, const uint8_t *pixels,
                                               int width, int height, size_t stride,
                                               bubble_format format, bubble_result *result);

BUBBLE_DETECTOR_API void bubble_detector_destroy(bubble_detector *detector);

#ifdef __cplusplus
}
#endif

#endif
