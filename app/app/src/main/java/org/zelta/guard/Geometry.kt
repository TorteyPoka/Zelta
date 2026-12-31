package org.zelta.guard

import org.json.JSONObject
import java.util.Arrays
import kotlin.math.*

// "Distance to the water" from Zelta.ipynb in Kotlin. Change both together; ParityTest compares them.

class Mask(val width: Int, val height: Int, val water: BooleanArray)

class CameraConfig(
    val heightM: Double = 0.5, val pitchDeg: Double = 15.0, val rollDeg: Double = 0.0, val hfovDeg: Double = 70.0,
    val calibrated: Calibration? = null, val distortion: DoubleArray? = null,
    val tiltErrorDeg: Double = 2.0, val heightErrorM: Double = 0.05,
) {
    class Calibration(val fx: Double, val fy: Double, val cx: Double, val cy: Double, val width: Int, val height: Int)

    init {
        require(heightErrorM >= 0 && heightErrorM < heightM) { "height_m must be larger than height_error_m" }
        require(hfovDeg > 0 && hfovDeg < 180) { "hfov_deg must be between 0 and 180" }
    }

    companion object {
        fun from(json: JSONObject): CameraConfig {
            val calibration = if (!json.has("fx")) null else Calibration(
                json.getDouble("fx"), json.getDouble("fy"), json.getDouble("cx"), json.getDouble("cy"),
                json.getInt("calib_width"), json.getInt("calib_height"))
            val bend = json.optJSONArray("distortion")?.let { a -> DoubleArray(5) { a.optDouble(it, 0.0) } }
            return CameraConfig(
                json.getDouble("height_m"), json.getDouble("pitch_deg"), json.optDouble("roll_deg", 0.0),
                json.optDouble("hfov_deg", 70.0), calibration, bend,
                json.optDouble("tilt_error_deg", 5.0), json.optDouble("height_error_m", 0.05))
        }
    }
}

/** distanceM is the best estimate; nearestM is the closest it could be, given the tilt and height errors. */
class WaterDistance(val seen: Boolean, val distanceM: Double? = null, val nearestM: Double? = null,
                    val cutOff: Boolean = false)

class GroundDistance(private val camera: CameraConfig) {
    private var width = 0
    private var height = 0
    private var rayX = DoubleArray(0)
    private var rayY = DoubleArray(0)

    private fun prepare(w: Int, h: Int) {
        if (w == width && h == height) return
        val c = camera.calibrated
        val fx = if (c != null) c.fx * w / c.width else w / 2.0 / tan(Math.toRadians(camera.hfovDeg) / 2)
        val fy = if (c != null) c.fy * h / c.height else fx
        val cx = if (c != null) c.cx * w / c.width else w / 2.0
        val cy = if (c != null) c.cy * h / c.height else h / 2.0
        rayX = DoubleArray(w * h)
        rayY = DoubleArray(w * h)
        for (v in 0 until h) for (u in 0 until w) {
            val x0 = (u + 0.5 - cx) / fx
            val y0 = (v + 0.5 - cy) / fy
            var x = x0
            var y = y0
            camera.distortion?.let { (k1, k2, p1, p2, k3) ->
                repeat(5) {                     // the same five rounds as OpenCV's undistortPoints
                    val r2 = x * x + y * y
                    val scale = 1 / (1 + ((k3 * r2 + k2) * r2 + k1) * r2)
                    val dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                    val dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
                    x = (x0 - dx) * scale
                    y = (y0 - dy) * scale
                }
            }
            rayX[v * w + u] = x
            rayY[v * w + u] = y
        }
        width = w
        height = h
    }

    /** Distance along the ground to the nearest water, ignoring a few stray columns. */
    private fun nearest(mask: Mask, pitchDeg: Double, rollDeg: Double, heightM: Double): Double? {
        val cosP = cos(Math.toRadians(pitchDeg))
        val sinP = sin(Math.toRadians(pitchDeg))
        val cosR = cos(Math.toRadians(rollDeg))
        val sinR = sin(Math.toRadians(rollDeg))
        val columns = DoubleArray(mask.width)
        var count = 0
        for (u in 0 until mask.width) {
            var best = Double.POSITIVE_INFINITY
            var any = false
            for (v in 0 until mask.height) {
                val i = v * mask.width + u
                if (!mask.water[i]) continue
                any = true
                val side = rayX[i] * cosR - rayY[i] * sinR
                val lower = rayX[i] * sinR + rayY[i] * cosR
                val down = lower * cosP + sinP
                if (down > 1e-6) best = min(best, heightM * hypot(side, cosP - lower * sinP) / down)
            }
            if (any) columns[count++] = best
        }
        Arrays.sort(columns, 0, count)
        return columns[min(count - 1, max(2, count / 100))].takeIf { it <= MAX_RANGE_M }
    }

    fun measure(mask: Mask, tilt: Tilt? = null): WaterDistance {
        if (mask.water.none { it }) return WaterDistance(false)
        prepare(mask.width, mask.height)
        val pitch = tilt?.pitchDeg ?: camera.pitchDeg
        val roll = tilt?.rollDeg ?: camera.rollDeg
        val best = nearest(mask, pitch, roll, camera.heightM)
        val near = nearest(mask, pitch + camera.tiltErrorDeg, roll, camera.heightM - camera.heightErrorM)
        val w = mask.width
        val bottom = (0 until w).count { u ->
            (max(0, mask.height - 2) until mask.height).any { v -> mask.water[v * w + u] }
        }
        val cutOff = bottom >= max(3, w / 100)
        return WaterDistance(true, best, if (cutOff) 0.0 else near, cutOff)
    }

    companion object { const val MAX_RANGE_M = 15.0 }
}

class Tilt(val pitchDeg: Double, val rollDeg: Double)
