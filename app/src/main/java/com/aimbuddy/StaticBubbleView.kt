package com.aimbuddy

import android.content.Context
import android.graphics.drawable.GradientDrawable
import android.widget.ImageView

/**
 * Plutana Assist's floating launcher button. It deliberately uses the same adaptive application
 * icon as the Android launcher, so the overlay and installed app have one consistent identity.
 */
class StaticBubbleView(context: Context) : ImageView(context) {
    init {
        val diameter = (44 * resources.displayMetrics.density).toInt()
        layoutParams = android.view.ViewGroup.LayoutParams(diameter, diameter)
        scaleType = ScaleType.CENTER_INSIDE
        background = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(0xFF171B25.toInt())
        }
        clipToOutline = true
        setPadding(3, 3, 3, 3)
        setImageDrawable(context.packageManager.getApplicationIcon(context.packageName))
        contentDescription = "Plutana Assist"
        isClickable = true
        isFocusable = true
    }

    override fun performClick(): Boolean = super.performClick()
}