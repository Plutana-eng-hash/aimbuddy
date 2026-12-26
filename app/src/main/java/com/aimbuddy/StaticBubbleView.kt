package com.aimbuddy

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Shader
import android.graphics.BitmapFactory
import android.view.View
import kotlin.math.max
import kotlin.math.min

/**
 * The draggable in-game launcher for the menu. It uses the exact image supplied in the repository,
 * cropped to a circle and decoded once when the overlay is created.
 */
class StaticBubbleView(context: Context) : View(context) {
    private val icon: Bitmap = BitmapFactory.decodeResource(context.resources, R.drawable.aimbuddy_floating)
        ?: Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
    private val shader = BitmapShader(icon, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        isFilterBitmap = true
        this.shader = this@StaticBubbleView.shader
    }

    override fun performClick(): Boolean = super.performClick()

    override fun onSizeChanged(width: Int, height: Int, oldWidth: Int, oldHeight: Int) {
        if (width <= 0 || height <= 0) return
        val scale = max(width / icon.width.toFloat(), height / icon.height.toFloat())
        val dx = (width - icon.width * scale) * 0.5f
        val dy = (height - icon.height * scale) * 0.5f
        shader.setLocalMatrix(Matrix().apply {
            setScale(scale, scale)
            postTranslate(dx, dy)
        })
    }

    override fun onDraw(canvas: Canvas) {
        val radius = min(width, height) * 0.5f
        canvas.drawCircle(width * 0.5f, height * 0.5f, radius, paint)
    }
}
