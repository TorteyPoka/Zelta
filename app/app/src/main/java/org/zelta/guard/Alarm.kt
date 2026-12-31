package org.zelta.guard

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.VibrationEffect
import android.os.Vibrator
import kotlin.math.PI
import kotlin.math.sin

/** Which sound should play. Kept apart from the speaker so it can be tested. */
class AlarmRule {
    private var silenced: Level? = null

    /** FAULT stays quiet before the first connection, while the person is still setting up. */
    fun sound(level: Level, everConnected: Boolean): Level {
        if (level != silenced) silenced = null
        if (level == Level.FAULT && !everConnected) return Level.CLEAR
        return if (silenced != null) Level.CLEAR else level
    }

    /** Quiet until the level changes. */
    fun silence(level: Level) {
        silenced = level
    }
}

/** DANGER is a continuous siren, FAULT a double beep every three seconds, WARNING two soft beeps once. */
class Alarm(context: Context) {
    private val audio = context.getSystemService(AudioManager::class.java)
    @Suppress("DEPRECATION") private val vibrator = context.getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
    private var track: AudioTrack? = null
    private var playing = Level.CLEAR

    fun volumeIsOff() = audio.getStreamVolume(AudioManager.STREAM_ALARM) <=
        if (android.os.Build.VERSION.SDK_INT >= 28) audio.getStreamMinVolume(AudioManager.STREAM_ALARM) else 0

    fun play(level: Level) {
        if (level == playing) return
        stop()
        playing = level
        when (level) {
            Level.CLEAR -> return
            Level.WARNING -> start(tones(1.0, 0.5) { t -> if (t % 0.4 < 0.2 && t < 0.8) 660.0 else 0.0 },
                false, longArrayOf(0, 200, 200, 200))
            Level.DANGER -> start(tones(0.6, 1.0) { t -> if (t < 0.3) 950.0 else 1400.0 },
                true, longArrayOf(0, 500, 100))
            Level.FAULT -> start(tones(3.0, 0.8) { t -> if (t < 0.6 && t % 0.3 < 0.2) 520.0 else 0.0 },
                true, longArrayOf(0, 300, 2700))
        }
    }

    fun stop() {
        track?.let { runCatching { it.stop() }; it.release() }
        track = null
        vibrator.cancel()
        playing = Level.CLEAR
    }

    private fun start(samples: ShortArray, repeat: Boolean, buzz: LongArray) {
        val use = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM)
            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build()
        @Suppress("DEPRECATION")
        vibrator.vibrate(VibrationEffect.createWaveform(buzz, if (repeat) 0 else -1), use)
        // If the speaker cannot be used, vibration and the screen must keep working.
        track = runCatching { speaker(use, samples, repeat) }.getOrNull()
    }

    private fun speaker(use: AudioAttributes, samples: ShortArray, repeat: Boolean) =
        AudioTrack.Builder().setAudioAttributes(use)
            .setAudioFormat(AudioFormat.Builder().setSampleRate(RATE).setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(samples.size * 2).build().apply {
                write(samples, 0, samples.size)
                if (repeat) setLoopPoints(0, samples.size, -1)
                play()
            }

    private fun tones(seconds: Double, volume: Double, pitch: (Double) -> Double): ShortArray {
        var phase = 0.0
        return ShortArray((seconds * RATE).toInt()) { i ->
            val hertz = pitch(i.toDouble() / RATE)
            phase += 2 * PI * hertz / RATE
            if (hertz == 0.0) 0 else (sin(phase) * volume * Short.MAX_VALUE).toInt().toShort()
        }
    }

    private companion object { const val RATE = 22050 }
}
