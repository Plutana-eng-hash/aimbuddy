package com.aimbuddy.imagelab

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.components.containers.NormalizedKeypoint
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.interactivesegmenter.InteractiveSegmenter
import com.google.mediapipe.tasks.vision.interactivesegmenter.InteractiveSegmenterOptions
import com.google.mediapipe.tasks.vision.interactivesegmenter.Stroke
import kotlin.math.max

/**
 * Still-image object selection for the independent Image Lab.
 * This helper is intentionally not connected to screen capture, target tracking, or aim control.
 */
class ImageSegmenterEngine(context: Context) : AutoCloseable {
    private val segmenter: InteractiveSegmenter

    init {
        val base = BaseOptions.builder()
            .setModelAssetPath("interactive_segmentation.task")
            .setDelegate(Delegate.CPU)
            .build()
        val options = InteractiveSegmenterOptions.builder()
            .setBaseOptions(base)
            .build()
        segmenter = InteractiveSegmenter.createFromOptions(context, options)
    }

    fun bind(bitmap: Bitmap) {
        val safe = if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap
            else bitmap.copy(Bitmap.Config.ARGB_8888, false)
        try {
            segmenter.setImage(BitmapImageBuilder(safe).build())
        } finally {
            if (safe !== bitmap) safe.recycle()
        }
    }

    fun selectAt(x: Float, y: Float): MaskData {
        val stroke = Stroke.builder()
            .setBrushMode(Stroke.BrushMode.POSITIVE)
            .setPoints(listOf(NormalizedKeypoint.create(x.coerceIn(0f, 1f), y.coerceIn(0f, 1f))))
            .setCompleted(true)
            .build()
        val output = segmenter.segment(listOf(stroke))
        try {
            val width = output.width
            val height = output.height
            val buffer = ByteBufferExtractor.extract(output).asFloatBuffer()
            val pixelCount = width * height
            val channels = max(1, buffer.capacity() / max(1, pixelCount))
            val confidence = FloatArray(pixelCount)
            for (i in 0 until pixelCount) {
                val value = buffer.get(i * channels)
                confidence[i] = if (value.isFinite()) value.coerceIn(0f, 1f) else 0f
            }
            return MaskData(width, height, confidence)
        } finally {
            output.close()
        }
    }

    override fun close() = segmenter.close()

    data class MaskData(val width: Int, val height: Int, val confidence: FloatArray) {
        fun render(kind: Kind, opacity: Float): Bitmap {
            val pixels = IntArray(width * height)
            for (y in 0 until height) {
                for (x in 0 until width) {
                    val index = y * width + x
                    val selected = confidence[index] >= THRESHOLD
                    val edge = selected && (
                        x == 0 || y == 0 || x == width - 1 || y == height - 1 ||
                        confidence[index - 1] < THRESHOLD ||
                        confidence[index + 1] < THRESHOLD ||
                        confidence[index - width] < THRESHOLD ||
                        confidence[index + width] < THRESHOLD
                    )
                    val alpha = when (kind) {
                        Kind.PIXELS -> if (selected) (210 * confidence[index]).toInt() else 0
                        Kind.FILL -> if (selected) (150 * opacity * confidence[index]).toInt() else 0
                        Kind.OUTLINE -> if (edge) 245 else 0
                    }.coerceIn(0, 255)
                    val color = when (kind) {
                        Kind.PIXELS -> Color.rgb(90, 255, 220)
                        Kind.FILL -> Color.rgb(30, 190, 255)
                        Kind.OUTLINE -> Color.rgb(245, 250, 255)
                    }
                    pixels[index] = Color.argb(alpha, Color.red(color), Color.green(color), Color.blue(color))
                }
            }
            return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
        }

        companion object {
            private const val THRESHOLD = 0.5f
        }
    }

    enum class Kind { PIXELS, FILL, OUTLINE }
}
