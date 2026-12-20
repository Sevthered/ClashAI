"""The scrcpy server link: one device, one video socket, one control socket.

We run Genymobile's own ``scrcpy-server`` (it ships with every scrcpy release) and speak its protocol
directly instead of driving the ``scrcpy`` client, so frames arrive in this process without a window
and taps go over a socket instead of ``adb shell input`` (which starts a JVM per tap).

Protocol facts are for scrcpy **5.1** (``doc/develop.md`` and ``app/tests/test_control_msg_serialize.c``
at tag v5.1). The server refuses a client of another version, so bump SCRCPY_VERSION together with the
server binary. Two traps measured on the Mi 9 SE (2026-12-20):

* the server deletes its own jar from the device when it starts, so it is pushed on every ``open()``;
* the 64-byte device name is sent on the first socket only after **every** socket has connected, so the
  control socket must be opened before reading it, or both sides wait forever.
"""
from __future__ import annotations

import os
import random
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

SCRCPY_VERSION = "5.1"
SERVER_ENV = "SCRCPY_SERVER"
DEFAULT_SERVER = Path.home() / ".local" / "opt" / f"scrcpy-macos-aarch64-v{SCRCPY_VERSION}" / "scrcpy-server"
REMOTE_JAR = "/data/local/tmp/scrcpy-server.jar"

CODEC_H264 = 0x68323634          # "h264"
DEVICE_NAME_LEN = 64

PACKET_FLAG_SESSION = 1 << 63     # first bit of a 12-byte header: session packet (new capture size)
PACKET_FLAG_CONFIG = 1 << 62      # codec config (SPS/PPS), no PTS
PACKET_FLAG_KEY_FRAME = 1 << 61
PTS_MASK = PACKET_FLAG_KEY_FRAME - 1

# control message types (app/src/control_msg.h enum order)
MSG_INJECT_KEYCODE = 0
MSG_INJECT_TOUCH_EVENT = 2
MSG_EXPAND_NOTIFICATION_PANEL = 5
MSG_COLLAPSE_PANELS = 7

ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2      # AMOTION_EVENT_ACTION_* / AKEY_EVENT_ACTION_*
POINTER_ID_GENERIC_FINGER = -2                     # injected as TOOL_TYPE_FINGER / SOURCE_TOUCHSCREEN


# ------------------------------------------------------------------------------------------------------
# wire format (pure)
# ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Session:
    """A new capture session: the size every following frame (and every touch) is expressed in."""
    width: int
    height: int
    client_resized: bool = False


@dataclass(frozen=True)
class MediaPacket:
    data: bytes
    pts_us: Optional[int]     # None for config packets
    config: bool
    key_frame: bool


def parse_header(hdr: bytes) -> Union[Session, tuple[Optional[int], bool, bool, int]]:
    """A 12-byte video header -> Session, or (pts_us, config, key_frame, payload_size)."""
    if len(hdr) != 12:
        raise ValueError(f"video header must be 12 bytes, got {len(hdr)}")
    first = struct.unpack(">Q", hdr[:8])[0]
    if first & PACKET_FLAG_SESSION:
        flags, w, h = struct.unpack(">III", hdr)
        return Session(int(w), int(h), bool(flags & 1))
    size = struct.unpack(">I", hdr[8:])[0]
    config = bool(first & PACKET_FLAG_CONFIG)
    return (None if config else first & PTS_MASK), config, bool(first & PACKET_FLAG_KEY_FRAME), int(size)


def read_stream_item(recv_exact: Callable[[int], bytes]) -> Union[Session, MediaPacket]:
    """Read one session packet or one media packet from the video socket."""
    head = parse_header(recv_exact(12))
    if isinstance(head, Session):
        return head
    pts, config, key, size = head
    return MediaPacket(recv_exact(size), pts, config, key)


def parse_device_name(raw: bytes) -> str:
    if len(raw) != DEVICE_NAME_LEN:
        raise ValueError(f"device meta must be {DEVICE_NAME_LEN} bytes, got {len(raw)}")
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


def _u16fp(p: float) -> int:
    """scrcpy's sc_float_to_u16fp: [0, 1] -> u16 fixed point, 1.0 saturating to 0xffff."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"pressure {p} outside [0, 1]")
    return 0xFFFF if p >= 1.0 else int(p * 65536.0)


def touch_msg(action: int, x: int, y: int, width: int, height: int, *,
              pointer_id: int = POINTER_ID_GENERIC_FINGER, pressure: Optional[float] = None,
              action_button: int = 0, buttons: int = 0) -> bytes:
    """INJECT_TOUCH_EVENT (32 bytes). (x, y) are pixels in the CURRENT stream size (width, height); the
    server rescales to the display and drops the event if the size is not the one it is streaming."""
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"touch ({x}, {y}) outside the {width}x{height} stream")
    if pressure is None:
        pressure = 0.0 if action == ACTION_UP else 1.0
    return struct.pack(">BBqiiHHHII", MSG_INJECT_TOUCH_EVENT, action, pointer_id, int(x), int(y),
                       int(width), int(height), _u16fp(pressure), action_button, buttons)


def keycode_msg(action: int, keycode: int, repeat: int = 0, metastate: int = 0) -> bytes:
    """INJECT_KEYCODE (14 bytes)."""
    return struct.pack(">BBIII", MSG_INJECT_KEYCODE, action, keycode, repeat, metastate)


def server_args(scid: int, *, max_size: int, video_bit_rate: int, control: bool = True,
                max_fps: Optional[int] = None, log_level: str = "info") -> list[str]:
    """The ``app_process`` command line for a forward-tunnel, video-only (+control) server."""
    args = ["app_process", "/", "com.genymobile.scrcpy.Server", SCRCPY_VERSION,
            f"scid={scid:08x}", "tunnel_forward=true", "audio=false",
            f"control={'true' if control else 'false'}", f"max_size={int(max_size)}",
            f"video_bit_rate={int(video_bit_rate)}", "video_codec=h264", f"log_level={log_level}"]
    if max_fps:
        args.append(f"max_fps={int(max_fps)}")
    return args


def server_pattern(scid: int) -> str:
    """``pkill -f`` regex for exactly this server. The bracket keeps the pattern from matching the
    command line of the shell that runs pkill (which contains the pattern text, not the scid)."""
    h = f"{scid:08x}"
    return f"scid=[{h[0]}]{h[1:]}"


# ------------------------------------------------------------------------------------------------------
# the live link
# ------------------------------------------------------------------------------------------------------
def find_adb() -> str:
    adb = os.environ.get("ADB") or shutil.which("adb")
    if not adb:
        raise FileNotFoundError("adb not found: put it on PATH or set ADB=/path/to/adb")
    return adb


def find_server() -> Path:
    p = Path(os.environ.get(SERVER_ENV) or DEFAULT_SERVER).expanduser()
    if not p.is_file():
        raise FileNotFoundError(
            f"scrcpy-server {SCRCPY_VERSION} not found at {p}. It ships inside the scrcpy {SCRCPY_VERSION} "
            f"release archive (github.com/Genymobile/scrcpy/releases); point {SERVER_ENV} at it.")
    return p


class ScrcpyLink:
    """Context manager: ``with ScrcpyLink() as link: link.read_item(); link.send(msg)``.

    ``max_size`` caps the longer stream side. 1280 measured best on the Mi 9 SE (60 fps, 171 ms median
    inject-to-visible); the native 1080x2340 stream stalled for seconds at a time.
    """

    def __init__(self, serial: Optional[str] = None, *, max_size: int = 1280, video_bit_rate: int = 8_000_000,
                 max_fps: Optional[int] = None, control: bool = True, connect_timeout_s: float = 10.0):
        self.serial = serial or os.environ.get("ANDROID_SERIAL")
        self.max_size, self.video_bit_rate, self.max_fps = max_size, video_bit_rate, max_fps
        self.control_enabled = control
        self.connect_timeout_s = connect_timeout_s
        self.adb = find_adb()
        self.device_name: Optional[str] = None
        self.port: Optional[int] = None
        self._scid: Optional[int] = None
        self._server: Optional[subprocess.Popen] = None
        self.server_log: deque[str] = deque(maxlen=200)   # last lines the server printed
        self._log_thread: Optional[threading.Thread] = None
        self._video: Optional[socket.socket] = None
        self._control: Optional[socket.socket] = None

    # -- adb ---------------------------------------------------------------------------------------
    def _adb(self, *args: str, **kw) -> subprocess.CompletedProcess:
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + list(args)
        return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)

    # -- lifecycle ---------------------------------------------------------------------------------
    def open(self) -> "ScrcpyLink":
        scid = self._scid = random.randrange(1, 2 ** 31)
        self._adb("push", str(find_server()), REMOTE_JAR)
        out = self._adb("forward", "tcp:0", f"localabstract:scrcpy_{scid:08x}").stdout
        m = re.search(r"\d+", out)
        if not m:
            raise RuntimeError(f"adb forward did not report a port: {out!r}")
        self.port = int(m.group())
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + [
            "shell", f"CLASSPATH={REMOTE_JAR}"] + server_args(
            scid, max_size=self.max_size, video_bit_rate=self.video_bit_rate,
            control=self.control_enabled, max_fps=self.max_fps)
        self._server = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        # Drain the server's output for the whole session: an unread pipe fills (~64 KB) and then the
        # server blocks on its own logging, which stalls video and control mid-match.
        self._log_thread = threading.Thread(target=self._drain_log, args=(self._server,),
                                            name="scrcpy-server-log", daemon=True)
        self._log_thread.start()
        try:
            self._video = self._connect_first()
            if self.control_enabled:
                self._control = socket.create_connection(("127.0.0.1", self.port))
                self._control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.device_name = parse_device_name(self.recv_exact(DEVICE_NAME_LEN))
            codec = struct.unpack(">I", self.recv_exact(4))[0]
            if codec != CODEC_H264:
                raise RuntimeError(f"server sent codec id {codec:#x}, expected h264 "
                                   f"({'stream disabled' if codec in (0, 1) else 'unknown'})")
        except BaseException:
            self.close()
            raise
        return self

    def _drain_log(self, proc: subprocess.Popen) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for line in iter(stream.readline, b""):
                self.server_log.append(line.decode("utf-8", "replace").rstrip())
        except (OSError, ValueError):
            pass                                        # closed by close()

    def _connect_first(self) -> socket.socket:
        """Forward tunnels accept even before the server listens; the dummy byte says it really did."""
        deadline = time.monotonic() + self.connect_timeout_s
        while time.monotonic() < deadline:
            if self._server is not None and self._server.poll() is not None:
                if self._log_thread is not None:
                    self._log_thread.join(timeout=1)
                log = "\n".join(self.server_log)
                raise RuntimeError(f"scrcpy server exited ({self._server.returncode}): {log.strip()}")
            s = socket.create_connection(("127.0.0.1", self.port))
            s.settimeout(1.0)
            try:
                if s.recv(1):
                    s.settimeout(None)
                    return s
            except (socket.timeout, ConnectionError):
                pass
            s.close()
            time.sleep(0.1)
        raise TimeoutError(f"scrcpy server did not answer within {self.connect_timeout_s} s")

    def close(self) -> None:
        for s in (self._control, self._video):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._control = self._video = None
        if self._server is not None:
            if self._server.poll() is None:
                self._server.terminate()
                try:
                    self._server.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._server.kill()
            if self._server.stdout is not None:
                self._server.stdout.close()
            self._server = None
        if self._log_thread is not None:
            self._log_thread.join(timeout=1)
            self._log_thread = None
        if self._scid is not None:
            # Killing the local `adb shell` does not stop the device-side server: it notices a closed
            # socket only when it next writes a frame, which a static or dark screen may never trigger
            # (seen 2026-12-20). Kill it by its own scid; nothing else on the device carries that id.
            try:
                self._adb("shell", "pkill", "-f", server_pattern(self._scid), timeout=5)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                pass                                    # pkill exits 1 when it already ended
            self._scid = None
        if self.port is not None:
            try:
                self._adb("forward", "--remove", f"tcp:{self.port}")
            except subprocess.CalledProcessError:
                pass
            self.port = None

    def __enter__(self) -> "ScrcpyLink":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- io ----------------------------------------------------------------------------------------
    def recv_exact(self, n: int) -> bytes:
        if self._video is None:
            raise RuntimeError("link is not open")
        buf = bytearray()
        while len(buf) < n:
            chunk = self._video.recv(n - len(buf))
            if not chunk:
                raise EOFError("scrcpy video socket closed")
            buf += chunk
        return bytes(buf)

    def read_item(self) -> Union[Session, MediaPacket]:
        return read_stream_item(self.recv_exact)

    def send(self, msg: bytes) -> None:
        if self._control is None:
            raise RuntimeError("control socket is not open (control=False?)")
        self._control.sendall(msg)
