package org.zelta.guard

import android.content.Context
import java.io.File

class Settings(context: Context) {
    private val store = context.getSharedPreferences("zelta", Context.MODE_PRIVATE)
    val modelFile = File(context.filesDir, "model.onnx")

    var code: String
        get() = store.getString("code", "")!!
        set(value) = store.edit().putString("code", value).apply()
    var address: String
        get() = store.getString("address", "")!!
        set(value) = store.edit().putString("address", value).apply()
    var lastAddress: String
        get() = store.getString("last_address", "")!!
        set(value) = store.edit().putString("last_address", value).apply()
    var modelName: String
        get() = store.getString("model", "")!!
        set(value) = store.edit().putString("model", value).apply()
    var dangerDistance: Float
        get() = store.getFloat("danger", 2f)
        set(value) = store.edit().putFloat("danger", value).apply()

    /** What still has to be set up, or null when ready. */
    fun missing(): String? = when {
        code.isEmpty() -> "Enter the pairing code in Settings"
        !modelFile.exists() -> "Choose the water model in Settings"
        else -> null
    }

    companion object {
        /** "host" or "host:port"; null when empty or not usable. */
        fun parseAddress(text: String): Address? {
            val parts = text.trim().split(":")
            if (parts[0].isBlank() || parts.size > 2) return null
            val port = if (parts.size == 2) parts[1].toIntOrNull() ?: return null else 47801
            return if (port in 1..65535) Address(parts[0], port) else null
        }
    }
}
