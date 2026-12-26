#include "internal.h"
#include <android/asset_manager_jni.h>
#include <android/bitmap.h>
#include <jni.h>
#include <time.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

static void fail(JNIEnv *env, const char *message) {
    if ((*env)->ExceptionCheck(env))
        return;
    jclass cls = (*env)->FindClass(env, "java/lang/IllegalStateException");
    if (cls)
        (*env)->ThrowNew(env, cls, message);
}

JNIEXPORT jlong JNICALL Java_letmutex_bubblepop_NativeBubblePopC_create(JNIEnv *env, jobject self,
                                                                        jobject assets,
                                                                        jstring asset_path,
                                                                        jint threads) {
    AAssetManager *manager = AAssetManager_fromJava(env, assets);
    if (!manager || !asset_path) {
        fail(env, "Cannot open model asset");
        return 0;
    }
    const char *path = (*env)->GetStringUTFChars(env, asset_path, NULL);
    if (!path)
        return 0;
    AAsset *asset = AAssetManager_open(manager, path, AASSET_MODE_BUFFER);
    (*env)->ReleaseStringUTFChars(env, asset_path, path);
    if (!asset) {
        fail(env, "Cannot open model asset");
        return 0;
    }
    bubble_detector *detector =
        bubble_detector_create(AAsset_getBuffer(asset), AAsset_getLength(asset), threads);
    AAsset_close(asset);
    if (!detector)
        fail(env, "Cannot initialize BubblePop C with the bundled weights");
    return (jlong)(intptr_t)detector;
}

JNIEXPORT void JNICALL Java_letmutex_bubblepop_NativeBubblePopC_destroy(JNIEnv *env, jobject self,
                                                                        jlong handle) {
    bubble_detector_destroy((bubble_detector *)(intptr_t)handle);
}

JNIEXPORT void JNICALL Java_letmutex_bubblepop_NativeBubblePopC_warm(JNIEnv *env, jobject self,
                                                                     jlong handle) {
    bubble_detector *detector = (bubble_detector *)(intptr_t)handle;
    memset(detector->arena, 0, N * sizeof(float));
    bubble_net_forward(detector);
}

// Lock/pin only during preprocessing. The model then runs on the detector's own arena.
static int prepare(JNIEnv *env, bubble_detector *detector, jobject bitmap, jintArray argb,
                   jint width, jint height, letterbox *box) {
    if (width <= 0 || height <= 0 || (size_t)width > SIZE_MAX / 4 / height)
        return 0;
    if (bitmap) {
        AndroidBitmapInfo info;
        void *data;
        if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
            info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 || info.width != (uint32_t)width ||
            info.height != (uint32_t)height || info.stride < (size_t)width * 4 ||
            info.stride > SIZE_MAX / (size_t)height ||
            AndroidBitmap_lockPixels(env, bitmap, &data) != ANDROID_BITMAP_RESULT_SUCCESS)
            return 0;
        if (!data) {
            AndroidBitmap_unlockPixels(env, bitmap);
            return 0;
        }
        *box = bubble_detector_prepare(detector->arena, data, width, height, info.stride,
                                       BUBBLE_FORMAT_RGBA8);
        return AndroidBitmap_unlockPixels(env, bitmap) == ANDROID_BITMAP_RESULT_SUCCESS;
    }
    if (!argb || (*env)->GetArrayLength(env, argb) != (int64_t)width * height)
        return 0;
    jint *data = (*env)->GetIntArrayElements(env, argb, NULL);
    if (!data)
        return 0;
    // Android's 0xAARRGGBB IntArray is stored blue first on all supported ABIs.
    *box = bubble_detector_prepare(detector->arena, (const uint8_t *)data, width, height,
                                   (size_t)width * 4, BUBBLE_FORMAT_BGRA8);
    (*env)->ReleaseIntArrayElements(env, argb, data, JNI_ABORT);
    return 1;
}

// Matches core's unpackBubbles. Copy the contours before the next inference reuses the arena.
static jfloatArray pack(JNIEnv *env, const bubble_result *result) {
    jsize count = 0;
    for (uint32_t i = 0; i < result->count; ++i)
        count += 4 + 2 * result->bubbles[i].point_count;
    jfloatArray array = (*env)->NewFloatArray(env, count);
    if (!array || !count)
        return array;
    jfloat *data = (*env)->GetFloatArrayElements(env, array, NULL);
    if (!data)
        return NULL;
    jfloat *p = data;
    for (uint32_t i = 0; i < result->count; ++i) {
        const bubble_detection *b = result->bubbles + i;
        *p++ = b->confidence;
        *p++ = b->mask_probability;
        *p++ = (float)b->area_pixels;
        *p++ = (float)b->point_count;
        for (uint32_t j = 0; j < b->point_count; ++j) {
            *p++ = b->points[j].x;
            *p++ = b->points[j].y;
        }
    }
    (*env)->ReleaseFloatArrayElements(env, array, data, 0);
    return array;
}

JNIEXPORT jfloatArray JNICALL Java_letmutex_bubblepop_NativeBubblePopC_detect(
    JNIEnv *env, jobject self, jlong handle, jobject bitmap, jintArray argb, jint width,
    jint height, jfloat threshold, jdoubleArray times) {
    bubble_detector *detector = (bubble_detector *)(intptr_t)handle;
    letterbox box;
    bubble_result result;
    double start = now_ms();
    if (!prepare(env, detector, bitmap, argb, width, height, &box)) {
        fail(env, "Cannot read BubblePop input pixels");
        return NULL;
    }
    double ready = now_ms();
    bubble_net_forward(detector);
    double inferred = now_ms();
    if (bubble_detector_extract(detector->arena, box, threshold, &result) != BUBBLE_DETECTOR_OK) {
        fail(env, "BubblePop C contour buffer exhausted");
        return NULL;
    }
    double extracted = now_ms();
    jfloatArray out = pack(env, &result);
    if (!out) {
        fail(env, "Cannot pack BubblePop contours");
        return NULL;
    }
    jdouble durations[] = {ready - start, inferred - ready, extracted - inferred,
                           now_ms() - extracted};
    (*env)->SetDoubleArrayRegion(env, times, 0, 4, durations);
    return out;
}
