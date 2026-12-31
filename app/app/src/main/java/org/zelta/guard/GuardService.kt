package org.zelta.guard

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.wifi.WifiManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import java.net.InetAddress
import java.net.Socket

/** Keeps watching while the screen is off or another app is open. */
class GuardService : Service() {
    private val main = Handler(Looper.getMainLooper())
    private val rule = AlarmRule()
    private lateinit var alarm: Alarm
    private lateinit var notifications: NotificationManager
    private var wake: PowerManager.WakeLock? = null
    private var wifi: WifiManager.WifiLock? = null
    private var multicast: WifiManager.MulticastLock? = null
    private var detector: Detector? = null
    private var loader: Thread? = null
    @Volatile private var guard: Guard? = null
    @Volatile private var stopped = false
    private var shown: Pair<Level, String>? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        alarm = Alarm(this)
        notifications = getSystemService(NotificationManager::class.java)
        notifications.createNotificationChannel(NotificationChannel(QUIET, "Watching", NotificationManager.IMPORTANCE_LOW))
        notifications.createNotificationChannel(
            NotificationChannel(URGENT, "Danger and faults", NotificationManager.IMPORTANCE_HIGH).apply {
                setSound(null, null)            // Alarm.kt makes the sound, so it also works in silent mode
                lockscreenVisibility = Notification.VISIBILITY_PUBLIC
            })
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            STOP -> { stopSelf(); return START_NOT_STICKY }
            SILENCE -> { status?.let { rule.silence(it.level) }; alarm.stop(); return START_STICKY }
        }
        val type = if (Build.VERSION.SDK_INT >= 29) ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE else 0
        val first = notification(QUIET, "Zelta is starting", "")
        if (Build.VERSION.SDK_INT >= 29) startForeground(1, first, type) else startForeground(1, first)
        if (loader == null) begin()
        return START_STICKY
    }

    private fun begin() {
        running = true
        status = Status(Level.FAULT, "Loading the water model")
        wake = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "zelta:guard")
            .apply { @Suppress("WakelockTimeout") acquire() }
        val manager = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
        @Suppress("DEPRECATION")
        val mode = if (Build.VERSION.SDK_INT >= 29) WifiManager.WIFI_MODE_FULL_LOW_LATENCY else WifiManager.WIFI_MODE_FULL_HIGH_PERF
        wifi = manager.createWifiLock(mode, "zelta").apply { acquire() }
        multicast = manager.createMulticastLock("zelta").apply { acquire() }

        val settings = Settings(this)
        loader = Thread {
            try {
                val found = Detector(settings.modelFile.path)
                // The first run is slow, so do it before the first real picture.
                found.find(Frame(64, 48, IntArray(64 * 48)))
                synchronized(this) {
                    if (stopped) { found.close(); return@Thread }
                    detector = found
                    val link = DeviceLink(settings.code, Settings.parseAddress(settings.address),
                        Settings.parseAddress(settings.lastAddress), ::clock, ::openSocket,
                        onFound = { settings.lastAddress = "${it.host}:${it.port}" })
                    // The notebook's 0.5 s suits a camera on a cable; Wi-Fi and a phone need a little longer.
                    val alerts = AlertLogic(AlertConfig(settings.dangerDistance.toDouble(), faultAfterS = 1.5))
                    guard = Guard(link, found::find, alerts, ::clock) { new -> main.post { show(new) } }
                }
            } catch (error: Throwable) {
                main.post { show(Status(Level.FAULT, "The water model could not be loaded: ${error.message}", everConnected = true)) }
            }
        }.apply { start() }
        main.postDelayed(::checkAlive, 5000)
    }

    /** If the analysis ever hangs, say so instead of showing an old result. */
    private fun checkAlive() {
        if (stopped) return
        guard?.let {
            if (clock() - it.heartbeat > 6) show(Status(Level.FAULT, "The analysis has stopped. Stop and start watching again", everConnected = true))
        }
        main.postDelayed(::checkAlive, 2000)
    }

    private fun show(new: Status) {
        if (stopped) return
        status = new
        alarm.play(rule.sound(new.level, new.everConnected))
        val line = new.level to new.text
        if (line == shown) return
        val urgent = new.level == Level.DANGER || new.level == Level.FAULT && new.everConnected
        notifications.notify(1, notification(QUIET, title(new.level), new.text))
        if (shown?.first != new.level) {
            if (urgent) notifications.notify(2, notification(URGENT, title(new.level), new.text)) else notifications.cancel(2)
        }
        shown = line
    }

    private fun notification(channel: String, title: String, text: String): Notification {
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val silence = PendingIntent.getService(this, 1, Intent(this, GuardService::class.java).setAction(SILENCE),
            PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, channel).setSmallIcon(R.drawable.ic_drop).setContentTitle(title)
            .setContentText(text).setContentIntent(open).setOnlyAlertOnce(true)
            .setCategory(if (channel == URGENT) Notification.CATEGORY_ALARM else Notification.CATEGORY_SERVICE)
            .setOngoing(channel == QUIET)
            .addAction(Notification.Action.Builder(null, "Silence", silence).build()).build()
    }

    /** On Wi-Fi without internet Android would send this over mobile data, so pick the Wi-Fi network by hand. */
    private fun openSocket(target: InetAddress): Socket {
        val networks = getSystemService(ConnectivityManager::class.java)
        @Suppress("DEPRECATION")
        for (network in networks.allNetworks) {
            val wifi = networks.getNetworkCapabilities(network)?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true
            val local = networks.getLinkProperties(network)?.routes
                ?.any { !it.isDefaultRoute && it.matches(target) } == true
            if (wifi && local) return network.socketFactory.createSocket()
        }
        return Socket()                          // the phone's own hotspot
    }

    override fun onDestroy() {
        synchronized(this) { stopped = true }
        running = false
        status = null
        main.removeCallbacksAndMessages(null)
        alarm.stop()
        notifications.cancel(2)
        val oldGuard = guard
        val oldDetector = detector
        Thread {                                 // wait for the last picture without freezing the screen
            oldGuard?.close()
            oldDetector?.close()
        }.start()
        listOfNotNull(wifi).forEach { if (it.isHeld) it.release() }
        multicast?.let { if (it.isHeld) it.release() }
        wake?.let { if (it.isHeld) it.release() }
        super.onDestroy()
    }

    companion object {
        const val STOP = "stop"
        const val SILENCE = "silence"
        private const val QUIET = "watching"
        private const val URGENT = "urgent"
        @Volatile var running = false
            private set
        @Volatile var status: Status? = null

        fun clock() = SystemClock.elapsedRealtime() / 1000.0

        fun title(level: Level) = when (level) {
            Level.CLEAR -> "No water seen"
            Level.WARNING -> "Warning: water in view"
            Level.DANGER -> "DANGER: water is close"
            Level.FAULT -> "Not protecting: check the child"
        }
    }
}
