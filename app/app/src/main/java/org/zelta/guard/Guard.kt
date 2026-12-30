package org.zelta.guard

import android.graphics.Bitmap
import android.graphics.BitmapFactory

/** What the screen, the notification and the alarm show. */
class Status(val level: Level, val text: String, val picture: Bitmap? = null, val mask: Mask? = null,
             val connected: Boolean = false, val everConnected: Boolean = false, val framesPerSecond: Double = 0.0)

/** Takes pictures from the link and analyses them until closed. */
class Guard(private val link: DeviceLink, private val findWater: (Frame) -> Mask, private val alerts: AlertLogic,
            private val clock: () -> Double, private val onStatus: (Status) -> Unit) {
    @Volatile private var running = true
    @Volatile var heartbeat = clock()        // the service raises a fault if this stops moving
        private set
    private var everConnected = false
    private var rate = 0.0
    private var lastFrame = 0.0
    private val thread = Thread(::run, "zelta-guard").apply { start() }

    fun close() {
        running = false
        link.close()
        thread.join(5000)
    }

    private fun run() {
        var camera: CameraConfig? = null
        var analyser: Analyser? = null
        while (running) {
            heartbeat = clock()
            try {
                val packet = link.take(250)
                everConnected = everConnected || link.connected
                if (link.camera !== camera || analyser == null) {
                    camera = link.camera
                    analyser = Analyser(findWater, camera ?: CameraConfig(), alerts, clock)
                }
                val picture = packet?.jpeg?.let { BitmapFactory.decodeByteArray(it, 0, it.size) }
                if (packet == null || picture == null) {
                    // A short gap between pictures is normal, so the last status stays until it becomes a fault.
                    val before = alerts.level
                    val why = packet?.problem ?: if (packet != null) "Damaged picture from the child device" else link.status
                    val result = analyser.waiting(why)
                    if (packet != null || !link.connected || result.level != before || result.level == Level.FAULT) {
                        publish(result, null)
                    }
                    continue
                }
                val pixels = IntArray(picture.width * picture.height)
                picture.getPixels(pixels, 0, picture.width, 0, 0, picture.width, picture.height)
                val result = analyser.step(Frame(picture.width, picture.height, pixels), packet.arrived, packet.tilt)
                val now = clock()
                if (lastFrame > 0) rate = 0.8 * rate + 0.2 / maxOf(0.001, now - lastFrame)
                lastFrame = now
                publish(result, picture)
            } catch (error: Exception) {
                if (!running) return
                val level = alerts.update(clock())
                publish(Result(level, "Analysis failed: ${error.message}", null, null), null)
                Thread.sleep(200)
            }
        }
    }

    private fun publish(result: Result, picture: Bitmap?) {
        if (running) onStatus(Status(result.level, result.text, picture, result.mask, link.connected, everConnected, rate))
    }
}
