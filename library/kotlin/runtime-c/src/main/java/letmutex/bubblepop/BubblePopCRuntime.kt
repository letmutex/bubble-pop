package letmutex.bubblepop

import android.content.Context
import android.content.res.AssetManager
import android.graphics.Bitmap
import kotlin.time.TimeMark
import kotlin.time.TimeSource

/**
 * CPU-only BubblePop runtime. The thread count includes the calling thread.
 * Reuse one instance for successive pages and call release when done.
 * Detection and prewarming are synchronous and should run off the UI thread.
 */
@Suppress("FunctionName")
fun BubblePopCRuntime(context: Context, threads: Int = 4): BubbleRuntime {
    require(threads in 1..16) { "Thread count must be between 1 and 16" }
    return AndroidBubblePopC(context.applicationContext.assets, threads)
}

private class AndroidBubblePopC(
    private val assets: AssetManager,
    private val threads: Int,
) : BubbleRuntime {
    override val name = "BubblePop C CPU"

    @Volatile
    override var status = RuntimeStatus(RuntimeState.NOT_INITIALIZED)
        private set

    // The same monitor protects creation, native scratch buffers and destruction.
    private var handle = 0L

    private fun initialize() {
        if (handle == 0L) {
            handle = NativeBubblePopC.create(assets, MODEL_ASSET_PATH, threads)
            check(handle != 0L) { "Could not initialize $name" }
        }
    }

    @Synchronized
    override fun prewarm(invokeOnce: Boolean): RuntimeStatus {
        check(!status.isReleased) { "$name runtime has been released" }
        status = RuntimeStatus(RuntimeState.PREWARMING)
        val started = TimeSource.Monotonic.markNow()
        status = try {
            initialize()
            if (invokeOnce) NativeBubblePopC.warm(handle)
            RuntimeStatus(RuntimeState.READY, started.ms())
        } catch (error: RuntimeException) {
            RuntimeStatus(RuntimeState.FAILED, error = error.message)
        }
        return status
    }

    @Synchronized
    override fun detect(
        image: Any,
        width: Int,
        height: Int,
        confidenceThreshold: Float,
    ): InferencePayload {
        check(!status.isReleased) { "$name runtime has been released" }
        require(confidenceThreshold in 0f..1f) { "Confidence threshold must be between 0 and 1" }
        require(width > 0 && height > 0) { "Invalid image dimensions" }
        when (image) {
            is Bitmap -> require(!image.isRecycled && image.config == Bitmap.Config.ARGB_8888 &&
                image.width == width && image.height == height) { "Expected a matching ARGB_8888 bitmap" }
            is IntArray -> require(image.size.toLong() == width.toLong() * height) {
                "ARGB pixel count must equal width * height"
            }
            else -> throw IllegalArgumentException("Expected Bitmap or ARGB pixels")
        }

        try {
            val initializationMs = if (handle == 0L) {
                status = RuntimeStatus(RuntimeState.PREWARMING)
                val started = TimeSource.Monotonic.markNow()
                initialize()
                started.ms()
            } else 0.0
            val times = DoubleArray(4)
            val packed = NativeBubblePopC.detect(
                handle, image as? Bitmap, image as? IntArray, width, height, confidenceThreshold, times,
            )
            status = RuntimeStatus(RuntimeState.READY, status.initializationMs ?: initializationMs)
            return InferencePayload(
                packed, times[1],
                listOf(
                    PhaseTiming(Phase.RuntimeInitialization, initializationMs),
                    PhaseTiming(Phase.Preprocessing, times[0]),
                    PhaseTiming(Phase.Inference, times[1]),
                    // C extracts and simplifies each component during the same pass.
                    PhaseTiming(Phase.ComponentsScoring, times[2]),
                    PhaseTiming(Phase.ResultPacking, times[3]),
                ),
            )
        } catch (error: RuntimeException) {
            status = RuntimeStatus(RuntimeState.FAILED, error = error.message)
            throw error
        }
    }

    @Synchronized
    override fun release() {
        if (handle != 0L) NativeBubblePopC.destroy(handle)
        handle = 0L
        status = RuntimeStatus(RuntimeState.RELEASED)
    }
}

private const val MODEL_ASSET_PATH = "bubblepop_fp16.bin"

private fun TimeMark.ms() = elapsedNow().inWholeNanoseconds / 1_000_000.0

private object NativeBubblePopC {
    init {
        System.loadLibrary("bubblepop_c_jni")
    }

    external fun create(assets: AssetManager, assetPath: String, threads: Int): Long
    external fun warm(handle: Long)
    external fun destroy(handle: Long)
    external fun detect(
        handle: Long,
        bitmap: Bitmap?,
        argb: IntArray?,
        width: Int,
        height: Int,
        threshold: Float,
        times: DoubleArray,
    ): FloatArray
}
