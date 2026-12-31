"""The child device's video service, spoken to the way the phone app does."""
import json
import socket
import ssl
import struct
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "device"))
import zelta_device as zd  # noqa: E402
from scenes import scene  # noqa: E402


@pytest.fixture(scope="module")
def device(tmp_path_factory):
    folder = tmp_path_factory.mktemp("device")
    writer = cv2.VideoWriter(str(folder / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for i in range(10):
        writer.write(scene(1.5, size=(240, 320), seed=i)[0][..., ::-1])
    writer.release()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = {**zd.DEFAULTS, "source": str(folder / "v.avi")}
    made = zd.Device(config, folder / "id", port)
    threading.Thread(target=made.run, daemon=True).start()
    time.sleep(0.5)
    return made


def connect(device):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    connection = context.wrap_socket(socket.create_connection(("127.0.0.1", device.port), 5))
    return connection, connection.getpeercert(binary_form=True)


def receive(connection):
    def exactly(n):
        data = b""
        while len(data) < n:
            part = connection.recv(n - len(data))
            if not part:
                raise EOFError
            data += part
        return data
    text, jpeg = struct.unpack(">II", exactly(8))
    return json.loads(exactly(text)), exactly(jpeg)


def test_right_code_gets_live_pictures(device):
    connection, certificate = connect(device)
    connection.sendall((zd.proof(device.code, "phone", certificate) + "\n").encode())
    hello, _ = receive(connection)
    assert hello["proof"] == zd.proof(device.code, "device", certificate)
    assert hello["camera"]["height_m"] == 0.5
    began = time.monotonic()
    for _ in range(10):
        connection.sendall(b"\1")
        info, jpeg = receive(connection)
        assert info == {} and cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape == (240, 320, 3)
    assert 0.6 < time.monotonic() - began < 3          # paced at about 10 a second
    connection.close()


@pytest.mark.parametrize("role, code", [("phone", "WRONGWRONGWRONG2"), ("device", None)])
def test_wrong_code_or_echoed_proof_gets_nothing(device, role, code):
    connection, certificate = connect(device)
    connection.sendall((zd.proof(code or device.code, role, certificate) + "\n").encode())
    assert receive(connection) == ({"error": "wrong pairing code"}, b"")
    with pytest.raises((EOFError, OSError)):
        connection.sendall(b"\1")
        receive(connection)


def test_dead_camera_is_reported_not_frozen(device):
    stuck = zd.Camera.__new__(zd.Camera)
    stuck.ready, stuck.number, stuck.taken, stuck.jpeg = threading.Condition(), 5, time.monotonic() - 3, b"old"
    assert stuck.after(4, 0.01) == (4, b"")
    assert stuck.after(5, 0.01) == (5, b"")


def test_identity_is_private_and_kept(tmp_path):
    code, _, key = zd.load_identity(tmp_path / "id")
    assert zd.load_identity(tmp_path / "id")[0] == code and len(code) == 16
    assert key.stat().st_mode & 0o077 == 0 and (tmp_path / "id/pairing_code").stat().st_mode & 0o077 == 0


def test_unknown_setting_is_refused(tmp_path):
    (tmp_path / "c.json").write_text('{"hieght": 1}')
    with pytest.raises(SystemExit):
        zd.load_config(tmp_path / "c.json")


def test_calibration_picture_has_the_streamed_size(device, tmp_path, monkeypatch):
    (tmp_path / "c.json").write_text(json.dumps({"source": device.config["source"]}))
    monkeypatch.setattr(sys, "argv", ["zelta", "--config", str(tmp_path / "c.json"), "--picture", str(tmp_path / "p.jpg")])
    zd.main()
    assert cv2.imread(str(tmp_path / "p.jpg")).shape == (240, 320, 3)


def test_leaning_is_allowed_for_when_the_settings_do_not_say():
    assert zd.load_config("missing.json")["camera"]["tilt_error_deg"] == 5
