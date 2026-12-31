package org.zelta.guard

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

/** The phone must reach the same results as Zelta.ipynb. The answers come from tests/make_app_fixtures.py. */
@RunWith(RobolectricTestRunner::class)
class ParityTest {
    private val expected = JSONObject(resource("expected.json").readText())

    private fun same(json: JSONObject, key: String, actual: Double?, error: Double) {
        if (json.isNull(key)) assertNull(key, actual) else assertEquals(key, json.getDouble(key), actual!!, error)
    }

    @Test fun detectionAndDistanceMatchTheNotebook() {
        Detector(resource("stand_in.onnx").path).use { detector ->
            val scenes = expected.getJSONArray("scenes")
            for (i in 0 until scenes.length()) {
                val case = scenes.getJSONObject(i)
                val mask = detector.find(picture("scene$i.png"))
                assertEquals(case.getInt("width"), mask.width)
                assertEquals(case.getInt("height"), mask.height)
                val wanted = case.getString("mask")
                val different = mask.water.indices.count { mask.water[it] != (wanted[it] == '1') }
                assertTrue("scene $i: $different pixels differ", different <= mask.water.size / 1000)

                // Distance is checked on the notebook's own mask, so it must match almost exactly.
                val exact = Mask(mask.width, mask.height, BooleanArray(wanted.length) { wanted[it] == '1' })
                val water = GroundDistance(CameraConfig.from(case.getJSONObject("camera")))
                    .measure(exact, Tilt(case.getDouble("pitch"), case.getDouble("roll")))
                assertEquals(case.getBoolean("seen"), water.seen)
                assertEquals(case.getBoolean("cut_off"), water.cutOff)
                same(case, "distance", water.distanceM, 1e-6)
                same(case, "nearest", water.nearestM, 1e-6)
            }
        }
    }

    @Test fun alertsMatchTheNotebook() {
        val runs = expected.getJSONArray("alerts")
        for (r in 0 until runs.length()) {
            val run = runs.getJSONObject(r)
            val logic = AlertLogic(AlertConfig(warningDistanceM = if (run.isNull("warning")) null else run.getDouble("warning")))
            val steps = run.getJSONArray("steps")
            for (i in 0 until steps.length()) {
                val step = steps.getJSONObject(i)
                val water = if (step.isNull("water")) null else step.getJSONObject("water").let {
                    fun number(key: String) = if (it.isNull(key)) null else it.getDouble(key)
                    WaterDistance(it.getBoolean("seen"), number("distance"), number("nearest"), it.getBoolean("cut_off"))
                }
                assertEquals("run $r step $i", step.getString("level"), logic.update(step.getDouble("now"), water).name)
            }
        }
    }
}
