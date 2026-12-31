package org.zelta.guard

import java.util.Locale
import kotlin.math.sqrt

// "Warning and danger alerts" from Zelta.ipynb in Kotlin. Change both together; ParityTest compares them.

/** CLEAR means the camera sees no water. It is not a promise that the area is safe. */
enum class Level { CLEAR, WARNING, DANGER, FAULT }

class AlertConfig(
    val dangerDistanceM: Double = 2.0,
    val warningDistanceM: Double? = null,     // null means any water in view
    val confirmFrames: Int = 2,
    val windowFrames: Int = 3,
    val holdS: Double = 2.0,
    val faultAfterS: Double = 0.5,
)

/** Raises quickly, lowers slowly, and never treats a blind camera as clear. */
class AlertLogic(private val config: AlertConfig) {
    var level = Level.FAULT                   // until the first good frames arrive
        private set
    private val recent = ArrayDeque<Level>()
    private var lastGood: Double? = null
    private val lastSeen = mutableMapOf(Level.WARNING to Double.NEGATIVE_INFINITY,
                                        Level.DANGER to Double.NEGATIVE_INFINITY)

    fun classify(water: WaterDistance): Level {
        if (!water.seen) return Level.CLEAR
        val near = water.nearestM ?: return Level.WARNING
        if (near <= config.dangerDistanceM) return Level.DANGER
        return if (config.warningDistanceM == null || near <= config.warningDistanceM) Level.WARNING else Level.CLEAR
    }

    /** Call for every frame, and also while waiting. null means there was no usable frame. */
    fun update(now: Double, water: WaterDistance? = null): Level {
        if (water == null) {
            val good = lastGood
            if (good == null || now - good >= config.faultAfterS) {
                recent.clear()
                // Losing sight during DANGER may mean the child is in the water: stay in DANGER.
                if (level != Level.DANGER) level = Level.FAULT
            }
            return level
        }
        lastGood = now
        val raw = classify(water)
        recent.addLast(raw)
        while (recent.size > config.windowFrames) recent.removeFirst()
        var target = Level.CLEAR
        for (step in listOf(Level.WARNING, Level.DANGER)) {
            if (raw >= step) lastSeen[step] = now
            if (recent.count { it >= step } >= config.confirmFrames) target = step
        }
        if (level == Level.FAULT) {
            if (recent.size >= config.confirmFrames) level = target
        } else if (target > level) {
            level = target
        } else if (target < level && now - lastSeen.getValue(level) >= config.holdS) {
            level = target
        }
        return level
    }
}

/** A picture as packed RGB, the way Android's Bitmap.getPixels returns it. */
class Frame(val width: Int, val height: Int, val pixels: IntArray)

/** Why a frame cannot be trusted, or null. */
fun frameProblem(frame: Frame): String? {
    var count = 0
    var sum = 0.0
    var squares = 0.0
    for (y in 0 until frame.height step 8) for (x in 0 until frame.width step 8) {
        val p = frame.pixels[y * frame.width + x]
        val grey = ((p shr 16 and 255) + (p shr 8 and 255) + (p and 255)) / 3.0
        count++
        sum += grey
        squares += grey * grey
    }
    val mean = sum / count
    if (mean < 12) return "Camera is covered or it is too dark"
    if (sqrt(maxOf(0.0, squares / count - mean * mean)) < 3) return "Camera is covered or blank"
    return null
}

fun describe(water: WaterDistance): String {
    fun metres(value: Double) = String.format(Locale.US, "%.1f m", value)
    return when {
        !water.seen -> "The camera sees no water"
        water.cutOff -> "Water right in front of the child"
        water.distanceM != null -> "Water about ${metres(water.distanceM)} away"
        water.nearestM != null -> "Water about ${metres(water.nearestM)} away or more"
        else -> "Water in view, too far to measure"
    }
}

class Result(val level: Level, val text: String, val mask: Mask?, val water: WaterDistance?)

/** Everything that happens to one frame: find water, measure, decide. */
class Analyser(private val findWater: (Frame) -> Mask, camera: CameraConfig, private val alerts: AlertLogic,
               private val clock: () -> Double) {
    private val ground = GroundDistance(camera)

    fun waiting(problem: String) = Result(alerts.update(clock()), problem, null, null)

    /** taken is the time the frame arrived, on the same clock. */
    fun step(frame: Frame, taken: Double, tilt: Tilt?): Result {
        frameProblem(frame)?.let { return waiting(it) }
        val mask = findWater(frame)
        val water = ground.measure(mask, tilt)
        val now = clock()
        // An old picture may still raise an alert, but it must never say that all is clear now.
        if (now - taken > MAX_AGE_S && alerts.classify(water) == Level.CLEAR) {
            return Result(alerts.update(now), "This phone is too slow for this model. Use the \"fast\" one", mask, water)
        }
        return Result(alerts.update(now, water), describe(water), mask, water)
    }

    companion object { const val MAX_AGE_S = 1.5 }
}
