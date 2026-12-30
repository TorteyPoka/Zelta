package org.zelta.guard

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import java.io.File

class SettingsActivity : Activity() {
    private lateinit var settings: Settings

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        setContentView(R.layout.settings)
        settings = Settings(this)
        val code = findViewById<EditText>(R.id.code)
        val address = findViewById<EditText>(R.id.address)
        val danger = findViewById<EditText>(R.id.danger)
        if (state == null) {
            code.setText(settings.code.chunked(4).joinToString("-"))
            address.setText(settings.address)
            danger.setText(settings.dangerDistance.toString())
        }
        showModel()
        findViewById<Button>(R.id.choose).setOnClickListener {
            @Suppress("DEPRECATION")
            startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"), 1)
        }
        findViewById<Button>(R.id.save).setOnClickListener {
            val newCode = DeviceLink.tidy(code.text.toString())
            val metres = danger.text.toString().toFloatOrNull()
            val place = address.text.toString().trim()
            code.error = if (newCode.length == 16) null else "The code has 16 letters and numbers"
            danger.error = if (metres != null && metres in 0.5f..15f) null else "Enter 0.5 to 15"
            address.error = if (place.isEmpty() || Settings.parseAddress(place) != null) null else "Use an address such as 192.168.43.20"
            if (code.error == null && danger.error == null && address.error == null) {
                settings.code = newCode
                settings.dangerDistance = metres!!
                settings.address = place
                finish()
            }
        }
    }

    private fun showModel(text: String = settings.modelName.ifEmpty { "No model chosen yet" }) {
        findViewById<TextView>(R.id.model).text = text
    }

    @Deprecated("Still the simplest way without extra libraries")
    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        val uri = data?.data ?: return
        val button = findViewById<Button>(R.id.choose)
        button.isEnabled = false
        showModel("Checking the model")
        Thread {
            val message = runCatching { importModel(uri) }.exceptionOrNull()?.let { "Not used: ${it.message}" }
            runOnUiThread {
                button.isEnabled = true
                if (message == null) showModel() else showModel(message)
            }
        }.start()
    }

    /** Copies the file in and tries it once, so a wrong file is refused here and not during use. */
    private fun importModel(uri: Uri) {
        val copy = File(filesDir, "model.new")
        try {
            contentResolver.openInputStream(uri)!!.use { from -> copy.outputStream().use { from.copyTo(it) } }
            Detector(copy.path).use { it.find(Frame(64, 48, IntArray(64 * 48))) }
            check(copy.renameTo(settings.modelFile)) { "the file could not be saved" }
        } finally {
            copy.delete()
        }
        val name = contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { if (it.moveToFirst()) it.getString(0) else null }
        settings.modelName = name ?: "Model file"
    }
}
