package org.zelta.guard

import org.json.JSONObject
import java.io.DataInputStream
import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.net.SocketTimeoutException
import java.security.MessageDigest
import java.security.SecureRandom
import java.security.cert.X509Certificate
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLSocket
import javax.net.ssl.X509TrustManager

class Address(val host: String, val port: Int)

/** One picture from the device. jpeg is null when the device reports a problem instead. */
class Packet(val jpeg: ByteArray?, val problem: String?, val tilt: Tilt?, val arrived: Double)

/**
 * Stays connected to the child device and keeps only its newest picture. The protocol is described in
 * device/zelta_device.py.
 */
class DeviceLink(
    code: String,
    private val fixedAddress: Address?,
    private var lastAddress: Address?,
    private val clock: () -> Double,
    private val openSocket: (InetAddress) -> Socket = { Socket() },
    private val beaconPort: Int = 47800,
    private val onFound: (Address) -> Unit = {},
) {
    private val code = tidy(code)
    private val lock = Object()
    private var newest: Packet? = null
    @Volatile private var running = true
    @Volatile private var socket: Socket? = null
    @Volatile var status = "Looking for the child device"
        private set
    @Volatile var camera: CameraConfig? = null
        private set
    @Volatile var connected = false
        private set
    private val thread = Thread(::run, "zelta-link").apply { isDaemon = true; start() }

    /** The newest unread picture, or null if none arrived in time. */
    fun take(timeoutMs: Long): Packet? = synchronized(lock) {
        if (newest == null) lock.wait(timeoutMs)
        newest.also { newest = null }
    }

    fun close() {
        running = false
        thread.interrupt()
        runCatching { socket?.close() }
    }

    private fun run() {
        while (running) {
            try {
                val address = fixedAddress ?: discover() ?: lastAddress
                if (address == null) {
                    status = "Child device not found. Is it on, and on this phone's hotspot or Wi-Fi?"
                } else {
                    talk(address)
                }
            } catch (error: WrongCode) {
                status = error.message!!
            } catch (error: Exception) {
                if (running) status = "Connection to the child device lost"
            }
            connected = false
            if (running) try { Thread.sleep(500) } catch (_: InterruptedException) { }
        }
    }

    private fun discover(): Address? = DatagramSocket(null).use { listener ->
        listener.reuseAddress = true
        listener.bind(InetSocketAddress(beaconPort))
        val end = System.nanoTime() + 2_500_000_000
        val packet = DatagramPacket(ByteArray(500), 500)
        while (running) {
            val left = (end - System.nanoTime()) / 1_000_000
            if (left <= 0) break
            listener.soTimeout = left.toInt()
            packet.length = 500
            try {
                listener.receive(packet)
            } catch (_: SocketTimeoutException) {
                break
            }
            val json = runCatching { JSONObject(String(packet.data, 0, packet.length)) }.getOrNull() ?: continue
            val port = json.optInt("port")
            if (json.optInt("zelta") == 1 && port in 1..65535) return Address(packet.address.hostAddress!!, port)
        }
        null
    }

    private fun talk(address: Address) {
        status = "Connecting to the child device"
        val target = InetAddress.getByName(address.host)
        openSocket(target).use { plain ->
            socket = plain
            plain.connect(InetSocketAddress(target, address.port), 4000)
            plain.soTimeout = READ_TIMEOUT_MS
            plain.tcpNoDelay = true
            // The certificate is not checked here because the pairing code is tied to it just below.
            val tls = TLS.socketFactory.createSocket(plain, address.host, address.port, true) as SSLSocket
            tls.startHandshake()
            val certificate = tls.session.peerCertificates[0].encoded
            val out = tls.outputStream
            val input = DataInputStream(tls.inputStream.buffered(1 shl 16))
            out.write((proof(code, "phone", certificate) + "\n").toByteArray())
            out.flush()
            val (hello, _) = read(input)
            if (hello.has("error")) throw WrongCode("Wrong pairing code. Check it in Settings")
            val expected = proof(code, "device", certificate).toByteArray()
            if (!MessageDigest.isEqual(expected, hello.optString("proof").toByteArray())) {
                throw WrongCode("This is not your child device. Check the pairing code in Settings")
            }
            camera = CameraConfig.from(hello.getJSONObject("camera"))
            lastAddress = address
            onFound(address)
            connected = true
            status = "Waiting for a picture"
            while (running) {
                out.write(1)
                out.flush()
                val (info, jpeg) = read(input)
                val tilt = if (info.has("pitch_deg")) Tilt(info.getDouble("pitch_deg"), info.optDouble("roll_deg", 0.0)) else null
                val problem = if (jpeg == null) "Child device: " + info.optString("problem", "no picture") else null
                synchronized(lock) {
                    newest = Packet(jpeg, problem, tilt, clock())
                    lock.notifyAll()
                }
            }
        }
    }

    private fun read(input: DataInputStream): Pair<JSONObject, ByteArray?> {
        val textSize = input.readInt()
        val jpegSize = input.readInt()
        if (textSize !in 1..100_000 || jpegSize !in 0..8_000_000) throw IOException("bad message")
        val text = ByteArray(textSize).also(input::readFully)
        val jpeg = if (jpegSize == 0) null else ByteArray(jpegSize).also(input::readFully)
        return JSONObject(String(text)) to jpeg
    }

    private class WrongCode(message: String) : IOException(message)

    companion object {
        private const val READ_TIMEOUT_MS = 3000

        fun tidy(code: String) = code.uppercase().filter { it.isLetterOrDigit() }

        /** Shows knowledge of the code without sending it. Useless with any other certificate or role. */
        fun proof(code: String, role: String, certificate: ByteArray): String {
            val mac = Mac.getInstance("HmacSHA256").apply { init(SecretKeySpec(code.toByteArray(), "HmacSHA256")) }
            mac.update("$role\n".toByteArray())
            mac.update(MessageDigest.getInstance("SHA-256").digest(certificate))
            return mac.doFinal().joinToString("") { "%02x".format(it) }
        }

        private val TLS = SSLContext.getInstance("TLS").apply {
            val anyCertificate = object : X509TrustManager {
                override fun checkClientTrusted(chain: Array<X509Certificate>?, type: String?) = Unit
                override fun checkServerTrusted(chain: Array<X509Certificate>?, type: String?) = Unit
                override fun getAcceptedIssuers() = emptyArray<X509Certificate>()
            }
            init(null, arrayOf(anyCertificate), SecureRandom())
        }
    }
}
