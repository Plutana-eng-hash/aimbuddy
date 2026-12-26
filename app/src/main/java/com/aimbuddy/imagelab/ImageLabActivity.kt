package com.aimbuddy.imagelab

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import androidx.activity.compose.setContent
import androidx.lifecycle.lifecycleScope
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.min

/**
 * Standalone photo workspace. It never reads the display or a running app and never feeds
 * segmentation results into the aim-assist pipeline.
 */
class ImageLabActivity : AppCompatActivity() {
    private var engine: ImageSegmenterEngine? = null
    private var source by mutableStateOf<Bitmap?>(null)
    private var mask by mutableStateOf<ImageSegmenterEngine.MaskData?>(null)
    private var status by mutableStateOf("Choose a photo, then tap an object to create its pixel mask.")
    private var busy by mutableStateOf(false)

    private val picker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            try {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
                var sampleSize = 1
                while (bounds.outWidth / sampleSize > 1280 || bounds.outHeight / sampleSize > 1280) {
                    sampleSize *= 2
                }
                val decodeOptions = BitmapFactory.Options().apply {
                    inSampleSize = sampleSize
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                }
                contentResolver.openInputStream(uri)?.use { stream ->
                    source = BitmapFactory.decodeStream(stream, null, decodeOptions)
                    mask = null
                    status = "Photo loaded. Tap an object to segment it."
                    source?.let { engine?.bind(it) }
                }
            } catch (error: Exception) {
                status = "Couldn't open image: " + (error.message ?: "unknown error")
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                ImageLabScreen(
                    source = source,
                    mask = mask,
                    status = status,
                    busy = busy,
                    onPick = { picker.launch("image/*") },
                    onTap = ::segmentAt,
                    onBack = { finish() },
                    onFullscreen = ::setImmersiveMode,
                )
            }
        }
    }

    private fun segmentAt(x: Float, y: Float) {
        val bitmap = source ?: return
        if (busy) return
        busy = true
        status = "Creating object mask…"
        lifecycleScope.launch {
            try {
                val result = withContext(Dispatchers.Default) {
                    val current = engine ?: ImageSegmenterEngine(this@ImageLabActivity).also { engine = it }
                    current.bind(bitmap)
                    current.selectAt(x, y)
                }
                mask = result
                status = "Mask ready. Toggle pixels, outline, and fill independently."
            } catch (error: Exception) {
                status = "Segmentation failed: " + (error.message ?: error.javaClass.simpleName)
            } finally {
                busy = false
            }
        }
    }

    private fun setImmersiveMode(enabled: Boolean) {
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        if (enabled) {
            controller.hide(WindowInsetsCompat.Type.systemBars())
            controller.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        } else {
            controller.show(WindowInsetsCompat.Type.systemBars())
        }
    }

    override fun onDestroy() {
        engine?.close()
        engine = null
        super.onDestroy()
    }
}

@Composable
private fun ImageLabScreen(
    source: Bitmap?,
    mask: ImageSegmenterEngine.MaskData?,
    status: String,
    busy: Boolean,
    onPick: () -> Unit,
    onTap: (Float, Float) -> Unit,
    onBack: () -> Unit,
    onFullscreen: (Boolean) -> Unit,
) {
    var pixels by remember { mutableStateOf(true) }
    var outline by remember { mutableStateOf(true) }
    var fill by remember { mutableStateOf(true) }
    var opacity by remember { mutableStateOf(0.42f) }
    var fullscreen by remember { mutableStateOf(false) }
    var showOriginal by remember { mutableStateOf(false) }
    val pixelMask = remember(mask) { mask?.render(ImageSegmenterEngine.Kind.PIXELS, 1f) }
    val fillMask = remember(mask, opacity) { mask?.render(ImageSegmenterEngine.Kind.FILL, opacity) }
    val outlineMask = remember(mask) { mask?.render(ImageSegmenterEngine.Kind.OUTLINE, 1f) }
    DisposableEffect(pixelMask) {
        onDispose { pixelMask?.recycle() }
    }
    DisposableEffect(fillMask) {
        onDispose { fillMask?.recycle() }
    }
    DisposableEffect(outlineMask) {
        onDispose { outlineMask?.recycle() }
    }

    Column(
        Modifier.fillMaxSize().background(Color(0xFF080B10)).then(if (fullscreen) Modifier else Modifier.padding(16.dp)),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        if (!fullscreen) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("IMAGE LAB", color = Color.White, style = MaterialTheme.typography.titleLarge)
                TextButton(onClick = onBack) { Text("Back") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = onPick) { Text("Choose photo") }
                TextButton(onClick = { showOriginal = !showOriginal }) {
                    Text(if (showOriginal) "Show mask" else "Original")
                }
                TextButton(onClick = {
                    fullscreen = true
                    onFullscreen(true)
                }) { Text("Full-screen") }
            }
            Text(status, color = Color(0xFFB9C4D0), style = MaterialTheme.typography.bodySmall)
        }
        Box(
            Modifier.weight(1f).fillMaxWidth().background(Color(0xFF111923)),
            contentAlignment = Alignment.Center,
        ) {
            if (source == null) {
                Text("Your photo preview appears here", color = Color(0xFF8190A0))
            } else {
                Canvas(
                    Modifier.fillMaxSize().pointerInput(source, busy) {
                        detectTapGestures { point ->
                            val scale = min(size.width / source.width.toFloat(), size.height / source.height.toFloat())
                            val drawWidth = source.width * scale
                            val drawHeight = source.height * scale
                            val left = (size.width - drawWidth) / 2f
                            val top = (size.height - drawHeight) / 2f
                            val nx = (point.x - left) / drawWidth
                            val ny = (point.y - top) / drawHeight
                            if (nx in 0f..1f && ny in 0f..1f) onTap(nx, ny)
                        }
                    },
                ) {
                    val scale = min(size.width / source.width.toFloat(), size.height / source.height.toFloat())
                    val drawWidth = source.width * scale
                    val drawHeight = source.height * scale
                    val left = (size.width - drawWidth) / 2f
                    val top = (size.height - drawHeight) / 2f
                    val dst = IntSize(drawWidth.toInt().coerceAtLeast(1), drawHeight.toInt().coerceAtLeast(1))
                    drawImage(source.asImageBitmap(), dstOffset = androidx.compose.ui.unit.IntOffset(left.toInt(), top.toInt()), dstSize = dst)
                    if (!showOriginal && mask != null) {
                        if (fill) fillMask?.let { drawMask(it, left, top, drawWidth, drawHeight) }
                        if (pixels) pixelMask?.let { drawMask(it, left, top, drawWidth, drawHeight) }
                        if (outline) outlineMask?.let { drawMask(it, left, top, drawWidth, drawHeight) }
                    }
                }
            }
            if (fullscreen) {
                TextButton(
                    onClick = {
                        fullscreen = false
                        onFullscreen(false)
                    },
                    modifier = Modifier.align(Alignment.TopEnd).padding(8.dp),
                ) { Text("Exit full-screen", color = Color.White) }
            }
        }
        if (!fullscreen) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("Pixel glow", color = Color.White)
                Switch(checked = pixels, onCheckedChange = { pixels = it })
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("Boundary outline", color = Color.White)
                Switch(checked = outline, onCheckedChange = { outline = it })
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("Transparent fill", color = Color.White)
                Switch(checked = fill, onCheckedChange = { fill = it })
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text("Fill opacity", color = Color.White, modifier = Modifier.padding(end = 12.dp))
                Slider(value = opacity, onValueChange = { opacity = it }, valueRange = 0.05f..0.9f)
            }
        }
    }
}

private fun DrawScope.drawMask(
    bitmap: Bitmap,
    left: Float,
    top: Float,
    width: Float,
    height: Float,
) {
    drawImage(
        bitmap.asImageBitmap(),
        dstOffset = androidx.compose.ui.unit.IntOffset(left.toInt(), top.toInt()),
        dstSize = IntSize(width.toInt().coerceAtLeast(1), height.toInt().coerceAtLeast(1)),
    )
}
