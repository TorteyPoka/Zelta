package org.zelta.guard

import android.graphics.BitmapFactory
import java.io.File

fun resource(name: String) = File(Helpers::class.java.getResource("/$name")!!.toURI())

object Helpers

fun picture(name: String): Frame {
    val bitmap = BitmapFactory.decodeFile(resource(name).path)
    val pixels = IntArray(bitmap.width * bitmap.height)
    bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
    return Frame(bitmap.width, bitmap.height, pixels)
}

val DARK = Frame(64, 48, IntArray(64 * 48))
