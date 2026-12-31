#!/usr/bin/env python3
"""Zelta child device: sends the camera's video to the caregiver's phone, which looks for water in it.

Runs on the Orange Pi. Needs only Python 3.8+, OpenCV and the openssl command.

How the phone and the device talk
  1. Every second the device announces itself on the local network (UDP port 47800).
  2. The phone connects over TLS (TCP port 47801). Both sides prove they know the pairing code, tied to the
     certificate in use, so nobody else can watch the child or pretend to be the device.
  3. The phone asks for each frame with one byte, so a slow link lowers the frame rate and never builds a delay.
  Every message from the device: two 4-byte big-endian lengths, then JSON, then a JPEG (which may be empty).
"""
import argparse
import hashlib
import hmac
import json
import os
import secrets
import socket
import ssl
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2

BEACON_PORT = 47800
STREAM_PORT = 47801
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"      # no 0, O, 1 or I, which are easy to mix up
STALE_S = 1.0         # a frame older than this is reported as a camera problem, never sent as if it were live
MAX_PHONES = 3

DEFAULTS = {
    "name": "Zelta",
    "source": 0,                  # camera number, a GStreamer pipeline, or a video file for a trial run
    "width": 640, "height": 480, "fps": 10, "jpeg_quality": 80,
    "camera": {                   # MEASURE these on the finished device; see the README
        "height_m": 0.5, "pitch_deg": 15.0, "roll_deg": 0.0, "hfov_deg": 70.0,
        "tilt_error_deg": 5.0,    # there is no motion sensor, and the body leans while walking
    },
}


def load_config(path):
    given = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    unknown = given.keys() - DEFAULTS.keys()
    if unknown:
        raise SystemExit(f"Unknown setting in {path}: {', '.join(sorted(unknown))}")
    return {**DEFAULTS, **given, "camera": {**DEFAULTS["camera"], **given.get("camera", {})}}


def load_identity(folder):
    """The pairing code and certificate, made on the first run and kept private to this user."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    code_file, cert, key = folder / "pairing_code", folder / "cert.pem", folder / "key.pem"
    if not code_file.exists():
        with open(os.open(code_file, os.O_WRONLY | os.O_CREAT, 0o600), "w") as f:
            f.write("".join(secrets.choice(ALPHABET) for _ in range(16)))
    if not (cert.exists() and key.exists()):
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                        "-nodes", "-days", "7300", "-subj", "/CN=zelta-device",
                        "-keyout", str(key), "-out", str(cert)], check=True, capture_output=True)
        key.chmod(0o600)
    return code_file.read_text().strip(), cert, key


def pretty(code):
    return "-".join(code[i:i + 4] for i in range(0, len(code), 4))


def proof(code, role, certificate_der):
    """Shows knowledge of the code without sending it. Useless with any other certificate or role."""
    message = role.encode() + b"\n" + hashlib.sha256(certificate_der).digest()
    return hmac.new(code.encode(), message, hashlib.sha256).hexdigest()


class Camera:
    """Reads the camera in the background, keeps only the newest frame, and reopens the camera if it fails."""

    def __init__(self, config):
        self.config = config
        self.ready = threading.Condition()
        self.number, self.taken, self.jpeg = 0, float("-inf"), b""
        threading.Thread(target=self._run, daemon=True).start()

    def _open(self):
        source = self.config["source"]
        if isinstance(source, str) and "!" in source:
            return cv2.VideoCapture(source, cv2.CAP_GSTREAMER), False
        is_file = isinstance(source, str) and Path(source).is_file()
        capture = cv2.VideoCapture(source)
        if not is_file:
            # MJPG first: many USB cameras cannot send raw video fast enough.
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config["width"])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config["height"])
        return capture, is_file

    def _run(self):
        gap = 1 / self.config["fps"]
        quality = [cv2.IMWRITE_JPEG_QUALITY, self.config["jpeg_quality"]]
        while True:
            capture, is_file = self._open()
            failures, due = 0, time.monotonic()
            while capture.isOpened() and failures < 10:
                ok, frame = capture.read()
                if not ok:
                    if is_file:
                        break               # play a trial video again from the start
                    failures += 1
                    time.sleep(0.05)
                    continue
                failures = 0
                now = time.monotonic()
                if is_file:
                    time.sleep(max(0, due - now))
                elif now < due:
                    continue                # the camera is faster than needed; drop this frame
                due = max(due + gap, now)
                ok, data = cv2.imencode(".jpg", frame, quality)
                if ok:
                    with self.ready:
                        self.number, self.taken, self.jpeg = self.number + 1, time.monotonic(), data.tobytes()
                        self.ready.notify_all()
            capture.release()
            if not is_file or failures or not self.number:
                time.sleep(1)

    def after(self, number, timeout):
        """The newest frame if it is newer than `number`, as (number, jpeg). The JPEG is empty if none came."""
        with self.ready:
            self.ready.wait_for(lambda: self.number > number, timeout)
            fresh = self.number > number and time.monotonic() - self.taken < STALE_S
            return (self.number, self.jpeg) if fresh else (number, b"")


def send(connection, info, jpeg=b""):
    body = json.dumps(info).encode()
    connection.sendall(struct.pack(">II", len(body), len(jpeg)) + body + jpeg)


def read_line(connection, limit=200):
    data = b""
    while not data.endswith(b"\n"):
        byte = connection.recv(1)
        if not byte or len(data) >= limit:
            raise ConnectionError("bad greeting")
        data += byte
    return data.strip().decode("ascii", "replace")


class Device:
    def __init__(self, config, identity_folder, port=STREAM_PORT):
        self.config, self.port = config, port
        self.code, cert, key = load_identity(identity_folder)
        self.certificate = ssl.PEM_cert_to_DER_cert(cert.read_text())
        self.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.tls.minimum_version = ssl.TLSVersion.TLSv1_2
        self.tls.load_cert_chain(cert, key)
        self.camera = Camera(config)
        self.places = threading.BoundedSemaphore(MAX_PHONES)

    def serve(self, raw, address):
        try:
            raw.settimeout(10)
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.tls.wrap_socket(raw, server_side=True) as connection:
                greeting = read_line(connection)
                if not hmac.compare_digest(greeting.encode(), proof(self.code, "phone", self.certificate).encode()):
                    send(connection, {"error": "wrong pairing code"})
                    print(f"{address}: refused, wrong pairing code", flush=True)
                    return
                send(connection, {"proof": proof(self.code, "device", self.certificate),
                                  "name": self.config["name"], "camera": self.config["camera"]})
                print(f"{address}: phone connected", flush=True)
                number = 0
                while connection.recv(1):           # one byte asks for one frame
                    number, jpeg = self.camera.after(number, 0.5)
                    send(connection, {} if jpeg else {"problem": "the camera is not sending pictures"}, jpeg)
        except (OSError, ConnectionError) as error:
            print(f"{address}: {error}", flush=True)
        finally:
            raw.close()
            self.places.release()
            print(f"{address}: closed", flush=True)

    def announce(self):
        message = json.dumps({"zelta": 1, "name": self.config["name"], "port": self.port}).encode()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            while True:
                try:
                    sender.sendto(message, ("255.255.255.255", BEACON_PORT))
                except OSError:
                    pass                            # no Wi-Fi yet; keep trying
                time.sleep(1)

    def run(self):
        threading.Thread(target=self.announce, daemon=True).start()
        with socket.create_server(("", self.port)) as server:
            print(f"Zelta device ready on port {self.port}", flush=True)
            while True:
                raw, address = server.accept()
                if not self.places.acquire(blocking=False):
                    raw.close()
                    continue
                threading.Thread(target=self.serve, args=(raw, address[0]), daemon=True).start()


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Send the camera's video to the Zelta phone app")
    parser.add_argument("--config", default=here / "config.json")
    parser.add_argument("--identity", default=Path.home() / ".zelta", help="folder for the pairing code and key")
    parser.add_argument("--port", type=int, default=STREAM_PORT)
    parser.add_argument("--show-code", action="store_true", help="print the pairing code and stop")
    parser.add_argument("--picture", metavar="FILE", help="save one picture for calibration and stop")
    args = parser.parse_args()
    if args.show_code:
        print(pretty(load_identity(args.identity)[0]))
        return
    if args.picture:
        camera, number, jpeg = Camera(load_config(args.config)), 0, b""
        for _ in range(10):                         # the first pictures can be too dark
            number, jpeg = camera.after(number, 5)
        if not jpeg:
            raise SystemExit("No picture. Stop the service first: sudo systemctl stop zelta-device")
        Path(args.picture).write_bytes(jpeg)
        print(f"Saved {args.picture}")
        return
    Device(load_config(args.config), args.identity, args.port).run()


if __name__ == "__main__":
    main()
