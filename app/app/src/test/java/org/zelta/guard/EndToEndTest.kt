package org.zelta.guard

import org.junit.After
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import java.io.File
import java.net.ServerSocket
import java.nio.file.Files

/**
 * Runs the real device service and connects the real app code to it.
 * Needs a Python with OpenCV:  ./gradlew test -Dzelta.python=/path/to/python
 */
@RunWith(RobolectricTestRunner::class)
class EndToEndTest {
    private val python = System.getProperty("zelta.python")
    private val folder = Files.createTempDirectory("zelta").toFile()
    private val port = ServerSocket(0).use { it.localPort }
    private var device: Process? = null
    private var guard: Guard? = null
    private var detector: Detector? = null
    @Volatile private var status: Status? = null
    private fun clock() = System.nanoTime() / 1e9

    @Before fun needsPython() = assumeTrue("zelta.python is not set", python != null)

    @After fun tidyUp() {
        guard?.close()
        detector?.close()
        device?.destroyForcibly()
        folder.deleteRecursively()
    }

    private fun script() = File("../../device/zelta_device.py").canonicalPath

    private fun startDevice() {
        val video = File(folder, "v.avi")
        if (!video.exists()) {
            val make = """
import cv2, sys
f = cv2.imread(sys.argv[1]); w = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*"MJPG"), 10, (f.shape[1], f.shape[0]))
[w.write(f) for _ in range(20)]; w.release()"""
            assertEquals(0, ProcessBuilder(python, "-c", make, resource("scene0.png").path, video.path).inheritIO().start().waitFor())
            File(folder, "config.json").writeText("""{"source": "${video.path}"}""")
        }
        device = ProcessBuilder(python, script(), "--config", "$folder/config.json", "--identity", "$folder/id", "--port", "$port")
            .redirectErrorStream(true).redirectOutput(File(folder, "log")).start()
    }

    private fun code(): String {
        val asked = ProcessBuilder(python, script(), "--identity", "$folder/id", "--show-code").start()
        return asked.inputStream.bufferedReader().readText().trim().also { asked.waitFor() }
    }

    private fun startApp(code: String, address: Address?) {
        val found = Detector(resource("stand_in.onnx").path).also { detector = it }
        val link = DeviceLink(code, address, null, ::clock)
        guard = Guard(link, found::find, AlertLogic(AlertConfig(faultAfterS = 1.5)), ::clock) { status = it }
    }

    private fun waitFor(what: String, seconds: Int = 12, test: (Status) -> Boolean) {
        val end = clock() + seconds
        while (clock() < end) {
            status?.let { if (test(it)) return }
            Thread.sleep(20)
        }
        fail("No $what. Last: ${status?.level} ${status?.text}\n${File(folder, "log").readText()}")
    }

    @Test fun findsTheDeviceRaisesDangerAndSurvivesALostConnection() {
        val code = code()
        startDevice()
        startApp(code, null)                                     // no address: must be found by itself
        waitFor("danger") { it.level == Level.DANGER && it.picture != null }
        assertTrue(status!!.text, status!!.text.contains("Water about 1."))
        assertEquals(320, status!!.picture!!.width)

        device!!.destroyForcibly().waitFor()
        waitFor("lost connection") { !it.connected }
        assertEquals("danger must not be cleared by a lost connection", Level.DANGER, status!!.level)

        startDevice()
        waitFor("reconnection") { it.connected && it.picture != null }
    }

    @Test fun aWrongCodeShowsNoPictures() {
        code()
        startDevice()
        startApp("AAAA-AAAA-AAAA-AAAA", Address("127.0.0.1", port))
        waitFor("refusal") { it.text.startsWith("Wrong pairing code") }
        assertEquals(Level.FAULT, status!!.level)
        assertNull(status!!.picture)
    }
}
