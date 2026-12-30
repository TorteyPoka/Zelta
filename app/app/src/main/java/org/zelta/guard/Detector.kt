package org.zelta.guard

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.*

/**
 * Finds water with the .onnx file saved by section 12 of Zelta.ipynb.
 * Prepares pictures exactly as the notebook's to_input does; ParityTest compares them.
 * Unlike the notebook it does not also check the mirrored picture, which would halve the speed.
 */
class Detector(path: String, threads: Int = 4) : AutoCloseable {
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val size: Int
    private val cutOff: Double
    private val input: FloatBuffer

    init {
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(threads)
            session = environment.createSession(path, options)
        }
        try {
            val meta = session.metadata.customMetadata["zelta"]
                ?: throw IllegalArgumentException("This is not a Zelta model. Use the .onnx file from section 12 of the notebook")
            val json = JSONObject(meta)
            size = json.getInt("image_size")
            val threshold = json.getDouble("threshold")
            cutOff = ln(threshold / (1 - threshold))
            input = ByteBuffer.allocateDirect(3 * size * size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        } catch (error: Exception) {
            session.close()
            throw error
        }
    }

    /** Raw water score per pixel at the model's working size, with the margin removed. */
    fun scores(frame: Frame): Triple<Int, Int, FloatArray> {
        val (width, height) = fill(frame)
        OnnxTensor.createTensor(environment, input, longArrayOf(1, 3, size.toLong(), size.toLong())).use { tensor ->
            session.run(mapOf("image" to tensor)).use { result ->
                val logits = (result[0] as OnnxTensor).floatBuffer
                val out = FloatArray(width * height)
                for (y in 0 until height) {
                    logits.position((y + MARGIN) * size + MARGIN)
                    logits.get(out, y * width, width)
                }
                return Triple(width, height, out)
            }
        }
    }

    fun find(frame: Frame): Mask {
        val (width, height, scores) = scores(frame)
        return Mask(width, height, removeSpecks(width, height, BooleanArray(scores.size) { scores[it] >= cutOff }))
    }

    private fun fill(frame: Frame): Pair<Int, Int> {
        val scale = (size - 2 * MARGIN).toDouble() / max(frame.width, frame.height)
        val width = max(1, Math.rint(frame.width * scale).toInt())
        val height = max(1, Math.rint(frame.height * scale).toInt())
        val columns = Axis(frame.width, width)
        val rows = Axis(frame.height, height)
        val mapX = IntArray(size) { mirror(it - MARGIN, width) }
        val mapY = IntArray(size) { mirror(it - MARGIN, height) }
        val across = FloatArray(frame.height * width)
        val small = FloatArray(width * height)
        for (channel in 0 until 3) {
            val shift = 16 - 8 * channel
            for (y in 0 until frame.height) for (x in 0 until width) {
                var sum = 0f
                for (k in columns.start[x] until columns.start[x + 1]) {
                    sum += (frame.pixels[y * frame.width + columns.index[k]] shr shift and 255) * columns.weight[k]
                }
                across[y * width + x] = sum
            }
            for (y in 0 until height) for (x in 0 until width) {
                var sum = 0f
                for (k in rows.start[y] until rows.start[y + 1]) sum += across[rows.index[k] * width + x] * rows.weight[k]
                small[y * width + x] = (Math.rint(sum.toDouble()).toFloat() / 255f - MEAN[channel]) / STD[channel]
            }
            for (y in 0 until size) {
                val row = mapY[y] * width
                for (x in 0 until size) input.put((channel * size + y) * size + x, small[row + mapX[x]])
            }
        }
        input.rewind()
        return width to height
    }

    override fun close() = session.close()

    /** Which source pixels, and how much of each, make every output pixel. Same rule as OpenCV's INTER_AREA. */
    private class Axis(from: Int, to: Int) {
        val start = IntArray(to + 1)
        val index: IntArray
        val weight: FloatArray

        init {
            val indices = ArrayList<Int>()
            val weights = ArrayList<Float>()
            val ratio = from.toDouble() / to
            for (i in 0 until to) {
                if (ratio >= 1) {
                    val a = i * ratio
                    val b = min(from.toDouble(), a + ratio)
                    var p = floor(a + 1e-9).toInt()
                    while (p < b - 1e-9) {
                        indices += p
                        weights += ((min(b, p + 1.0) - max(a, p.toDouble())) / (b - a)).toFloat()
                        p++
                    }
                } else {
                    val p = floor(i * ratio).toInt()
                    val f = (i + 1) - (p + 1) / ratio
                    val part = if (f <= 0 || p + 1 >= from) 0.0 else f - floor(f)
                    indices += p
                    weights += (1 - part).toFloat()
                    if (part > 0) {
                        indices += p + 1
                        weights += part.toFloat()
                    }
                }
                start[i + 1] = indices.size
            }
            index = indices.toIntArray()
            weight = weights.toFloatArray()
        }
    }

    companion object {
        private const val MARGIN = 16
        private const val MIN_AREA = 0.001
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

        private fun mirror(position: Int, length: Int): Int {
            if (length == 1) return 0
            var p = position
            while (p < 0 || p >= length) p = if (p < 0) -p else 2 * (length - 1) - p
            return p
        }

        /** Drops patches of touching pixels that are smaller than MIN_AREA of the picture. */
        fun removeSpecks(width: Int, height: Int, water: BooleanArray): BooleanArray {
            val left = water.copyOf()
            val keep = BooleanArray(water.size)
            val patch = IntArray(water.size)
            for (seed in water.indices) {
                if (!left[seed]) continue
                left[seed] = false
                patch[0] = seed
                var count = 1
                var next = 0
                while (next < count) {
                    val i = patch[next++]
                    val x = i % width
                    val y = i / width
                    for (v in max(0, y - 1)..min(height - 1, y + 1)) for (u in max(0, x - 1)..min(width - 1, x + 1)) {
                        val j = v * width + u
                        if (left[j]) {
                            left[j] = false
                            patch[count++] = j
                        }
                    }
                }
                if (count >= MIN_AREA * water.size) for (k in 0 until count) keep[patch[k]] = true
            }
            return keep
        }
    }
}
