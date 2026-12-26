package letmutex.bubblepop

import android.graphics.BitmapFactory
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class BubblePopCRuntimeTest {
    @Test
    fun detectsTheSameContoursFromBitmapAndArgb() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val runtime = BubblePopCRuntime(instrumentation.targetContext, threads = 2)
        val detector = BubbleDetector()
        val bitmap = instrumentation.context.assets.open("page-1.jpg").use {
            checkNotNull(BitmapFactory.decodeStream(it))
        }
        val w = bitmap.width
        val h = bitmap.height
        try {
            assertEquals(RuntimeState.NOT_INITIALIZED, runtime.status.state)
            assertTrue(runtime.prewarm().isReady)
            val result = detector.detect(bitmap, w, h, runtime)
            assertTrue(result.bubbleCount > 0)
            assertTrue(result.inferenceMs > 0)
            assertEquals(result.inferenceMs, result.phaseTimings.single {
                it.phase == Phase.Inference
            }.durationMs, 0.0)

            val argb = IntArray(w * h)
            bitmap.getPixels(argb, 0, w, 0, 0, w, h)
            assertEquals(result.bubbles, detector.detect(argb, w, h, runtime).bubbles)
            val all = detector.detect(bitmap, w, h, runtime, 0f)
            assertEquals(all.bubbles.filter { it.confidence >= 0.6f }, result.bubbles)
            assertEquals(all.bubbles.filter { it.confidence >= 0.95f },
                detector.detect(bitmap, w, h, runtime, 0.95f).bubbles)
        } finally {
            bitmap.recycle()
            runtime.release()
        }
        runtime.release()
        assertTrue(runtime.status.isReleased)
        assertTrue(runCatching { runtime.prewarm() }.exceptionOrNull() is IllegalStateException)
    }
}
