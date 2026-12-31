package org.zelta.guard

import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class AnalyserTest {
    private var now = 0.0
    private var delay = 0.1
    private var wet = false
    private val analyser = Analyser({ now += delay; Mask(100, 75, BooleanArray(7500) { wet && it > 4500 }) },
        CameraConfig(), AlertLogic(AlertConfig(faultAfterS = 1.5))) { now }
    private val frame = picture("scene0.png")

    @Test fun aSlowPhoneNeverSaysAllClearButStillRaisesDanger() {
        delay = 2.0
        repeat(5) { assertEquals(Level.FAULT, analyser.step(frame, now, null).level) }
        wet = true
        analyser.step(frame, now, null)
        assertEquals(Level.DANGER, analyser.step(frame, now, null).level)
    }

    @Test fun coveredLensBecomesAFault() {
        repeat(3) { analyser.step(frame, now, null) }
        assertEquals(Level.CLEAR, analyser.step(DARK, now, null).level)
        now += 2
        assertEquals(Level.FAULT, analyser.step(DARK, now, null).level)
    }

    @Test fun silenceLastsUntilTheLevelChanges() {
        val rule = AlarmRule()
        assertEquals(Level.CLEAR, rule.sound(Level.FAULT, false))      // still setting up
        assertEquals(Level.FAULT, rule.sound(Level.FAULT, true))
        assertEquals(Level.DANGER, rule.sound(Level.DANGER, true))
        rule.silence(Level.DANGER)
        assertEquals(Level.CLEAR, rule.sound(Level.DANGER, true))
        assertEquals(Level.WARNING, rule.sound(Level.WARNING, true))
        assertEquals(Level.DANGER, rule.sound(Level.DANGER, true))
    }

    @Test fun addresses() {
        assertEquals(47801, Settings.parseAddress("192.168.43.20")!!.port)
        assertEquals(5000, Settings.parseAddress("zelta.local:5000")!!.port)
        for (bad in listOf("", "a:b", "a:1:2", "a:99999")) assertNull(bad, Settings.parseAddress(bad))
    }
}
