package org.zelta.guard

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.os.Looper
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.io.File
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(qualifiers = "w400dp-h800dp-xxhdpi")
class ScreenTest {
    private fun shoot(activity: android.app.Activity, name: String) {
        val folder = System.getProperty("zelta.shots") ?: return
        val view = activity.window.decorView
        val bitmap = Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
        view.draw(Canvas(bitmap))
        File(folder, "$name.png").outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 90, it) }
    }

    @Test fun mainScreenShowsEachLevel() {
        val screen = Robolectric.buildActivity(MainActivity::class.java).setup().get()
        val level = screen.findViewById<TextView>(R.id.level)
        assertEquals("Not watching", level.text)
        assertEquals("Enter the pairing code in Settings", screen.findViewById<TextView>(R.id.detail).text)
        shoot(screen, "start")
        val picture = BitmapFactory.decodeFile(resource("scene0.png").path)
        val mask = Detector(resource("stand_in.onnx").path).use { it.find(picture("scene0.png")) }
        for ((state, text) in listOf(Level.CLEAR to "The camera sees no water", Level.WARNING to "Water about 3.1 m away",
                Level.DANGER to "Water about 1.6 m away", Level.FAULT to "Connection to the child device lost")) {
            GuardService.status = Status(state, text, picture.takeIf { state != Level.FAULT }, mask.takeIf { state == Level.DANGER },
                true, true, 4.2)
            shadowOf(Looper.getMainLooper()).idleFor(200, TimeUnit.MILLISECONDS)
            assertEquals(GuardService.title(state), level.text)
            shoot(screen, state.name.lowercase())
        }
        GuardService.status = null
    }

    @Test fun settingsRefuseBadValuesAndKeepGoodOnes() {
        val screen = Robolectric.buildActivity(SettingsActivity::class.java).setup().get()
        val settings = Settings(RuntimeEnvironment.getApplication())
        val code = screen.findViewById<EditText>(R.id.code)
        shoot(screen, "settings")
        code.setText("abcd")
        screen.findViewById<Button>(R.id.save).performClick()
        assertFalse(screen.isFinishing)
        code.setText("abcd-efgh-jkmn-pqrs")
        screen.findViewById<Button>(R.id.save).performClick()
        assertTrue(screen.isFinishing)
        assertEquals("ABCDEFGHJKMNPQRS", settings.code)
        assertEquals(2f, settings.dangerDistance)
        assertEquals("Choose the water model in Settings", settings.missing())
    }

    @Test fun theServiceStartsAnnouncesAProblemAndStops() {
        val app = RuntimeEnvironment.getApplication()
        val control = Robolectric.buildService(GuardService::class.java, android.content.Intent(app, GuardService::class.java))
        control.create().startCommand(0, 1)
        assertTrue(GuardService.running)
        val end = System.nanoTime() + 5_000_000_000
        while (System.nanoTime() < end && GuardService.status?.everConnected != true) {   // no model file is present
            shadowOf(Looper.getMainLooper()).idle()
            Thread.sleep(20)
        }
        assertTrue(GuardService.status!!.text, GuardService.status!!.text.startsWith("The water model could not be loaded"))
        control.destroy()
        assertFalse(GuardService.running)
        assertNull(GuardService.status)
    }
}
