package org.zelta.guard

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.AttributeSet
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import kotlin.math.min

class MainActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private lateinit var alarm: Alarm
    private val refresh = object : Runnable {
        override fun run() {
            show()
            main.postDelayed(this, 100)
        }
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        setContentView(R.layout.main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        alarm = Alarm(this)
        val service = Intent(this, GuardService::class.java)
        findViewById<Button>(R.id.toggle).setOnClickListener {
            when {
                GuardService.running -> stopService(service)
                Settings(this).missing() != null -> startActivity(Intent(this, SettingsActivity::class.java))
                else -> startForegroundService(service)
            }
        }
        findViewById<Button>(R.id.silence).setOnClickListener {
            startService(Intent(this, GuardService::class.java).setAction(GuardService.SILENCE))
        }
        findViewById<Button>(R.id.settings).setOnClickListener { startActivity(Intent(this, SettingsActivity::class.java)) }
        if (Build.VERSION.SDK_INT >= 33) requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
    }

    override fun onResume() {
        super.onResume()
        refresh.run()
    }

    override fun onPause() {
        main.removeCallbacks(refresh)
        super.onPause()
    }

    private fun show() {
        val on = GuardService.running
        val status = GuardService.status
        val level = findViewById<TextView>(R.id.level)
        val detail = findViewById<TextView>(R.id.detail)
        val settingUp = status != null && status.level == Level.FAULT && !status.everConnected
        level.setIfNew(when {
            status == null -> "Not watching"
            settingUp -> "Connecting"
            else -> GuardService.title(status.level)
        })
        detail.setIfNew(status?.text ?: Settings(this).missing() ?: "Press Start when the child device is on")
        val back = if (status == null || settingUp) getColor(R.color.panel) else COLOURS.getValue(status.level)
        findViewById<View>(R.id.banner).setBackgroundColor(back)
        val ink = if (status == null || settingUp) getColor(R.color.ink) else Color.BLACK
        level.setTextColor(ink)
        detail.setTextColor(ink)
        findViewById<PictureView>(R.id.picture).show(status)
        val speed = if (status?.connected == true) "%.1f pictures analysed per second".format(status.framesPerSecond) else ""
        findViewById<TextView>(R.id.note).setIfNew(
            if (alarm.volumeIsOff()) "The alarm volume is too low. Turn it up, or you may not hear a danger." else speed)
        findViewById<Button>(R.id.toggle).setIfNew(if (on) "Stop" else "Start")
        findViewById<Button>(R.id.silence).isEnabled = on
        findViewById<Button>(R.id.settings).isEnabled = !on
    }

    private fun TextView.setIfNew(new: String) {
        if (text.toString() != new) text = new
    }

    companion object {
        val COLOURS = mapOf(Level.CLEAR to 0xFF5AC85A.toInt(), Level.WARNING to 0xFFFFBE00.toInt(),
            Level.DANGER to 0xFFFF5A4D.toInt(), Level.FAULT to 0xFFC08CF0.toInt())
    }
}

/** The live picture with the water painted blue. */
class PictureView(context: Context, attributes: AttributeSet?) : View(context, attributes) {
    private var status: Status? = null
    private var overlay: Bitmap? = null
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    fun show(new: Status?) {
        if (new === status) return
        status = new
        overlay = new?.mask?.let { mask ->
            val colours = IntArray(mask.water.size) { if (mask.water[it]) 0x90008CFF.toInt() else 0 }
            Bitmap.createBitmap(colours, mask.width, mask.height, Bitmap.Config.ARGB_8888)
        }
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val picture = status?.picture ?: return
        val scale = min(width.toFloat() / picture.width, height.toFloat() / picture.height)
        val w = picture.width * scale
        val h = picture.height * scale
        val area = RectF((width - w) / 2, (height - h) / 2, (width + w) / 2, (height + h) / 2)
        canvas.drawBitmap(picture, null, area, paint)
        overlay?.let { canvas.drawBitmap(it, null, area, paint) }
    }
}
