"""FrameSource: decoded frames from a ScrcpyLink, newest frame wins.

The scrcpy server sends a frame only when the screen changes (8 s of a static login screen gave 11
frames), so a consumer must not wait for "the next frame" to learn the current state: ``latest()``
always returns the last decoded frame, and ``wait_newer()`` is only for when a change is expected.

Decode is PyAV (FFmpeg) on the host; measured 3.7 ms median for a 590x1280 frame to RGB on an M-series
Mac. PyAV is imported here, not in scrcpy_link/control, so the offline test lane needs no PyAV.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .scrcpy_link import MediaPacket, ScrcpyLink, Session


class LinkLost(RuntimeError):
    """The video or control connection to the phone broke (socket closed, decode error, dead server)."""


@dataclass(frozen=True)
class Frame:
    image: np.ndarray        # H x W x 3 uint8 (RGB), or H x W for gray
    index: int               # 1-based count of frames decoded since start()
    t_host: float            # time.perf_counter() when decode finished
    pts_us: Optional[int]    # device presentation time (relative to the stream start)
    decode_ms: float         # packet received -> frame converted

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]


class H264Decoder:
    """Feeds scrcpy media packets to an FFmpeg H.264 decoder. Config packets (SPS/PPS) are held and
    prepended to the next media packet, as the scrcpy client does."""

    def __init__(self, pixel_format: str = "rgb24"):
        import av  # noqa: PLC0415  -- optional dependency, only for live capture
        self._ctx = av.CodecContext.create("h264", "r")
        # As the scrcpy client does (AV_CODEC_FLAG_LOW_DELAY): output each frame as soon as it is decoded.
        # The server sends a frame only on screen change, so a frame held for reordering would stay
        # stale until the next change.
        self._ctx.flags |= av.codec.context.Flags.low_delay
        self._av = av
        self._config = b""
        self.pixel_format = pixel_format

    def feed(self, pkt: MediaPacket) -> list[np.ndarray]:
        if pkt.config:
            self._config = pkt.data
            return []
        data = self._config + pkt.data if self._config else pkt.data
        self._config = b""
        return [f.to_ndarray(format=self.pixel_format) for f in self._ctx.decode(self._av.Packet(data))]


class FrameSource:
    """Background reader over ``link``. ``start()`` then ``latest()`` / ``wait_newer()``; ``stop()`` ends it.
    A reader failure (socket closed, decode error) is re-raised by the next ``latest()``/``wait_newer()``."""

    def __init__(self, link: ScrcpyLink, pixel_format: str = "rgb24"):
        self.link = link
        self.decoder = H264Decoder(pixel_format)
        self.session: Optional[Session] = None
        self._latest: Optional[Frame] = None
        self._count = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._error: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "FrameSource":
        self._thread = threading.Thread(target=self._run, name="scrcpy-frames", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    @property
    def stream_size(self) -> Optional[tuple[int, int]]:
        """(width, height) of the current session: the frame touches must be expressed in."""
        s = self.session
        return None if s is None else (s.width, s.height)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                item = self.link.read_item()
                if isinstance(item, Session):
                    with self._cond:
                        self.session = item
                    continue
                t_rx = time.perf_counter()
                for img in self.decoder.feed(item):
                    t = time.perf_counter()
                    with self._cond:
                        self._count += 1
                        self._latest = Frame(img, self._count, t, item.pts_us, (t - t_rx) * 1000.0)
                        self._cond.notify_all()
        except BaseException as e:  # noqa: BLE001 -- surfaced to the consumer
            if not self._stop.is_set():
                with self._cond:
                    self._error = e
                    self._cond.notify_all()

    def _check(self) -> None:
        if self._error is not None:
            raise LinkLost("scrcpy frame reader failed") from self._error

    def latest(self) -> Optional[Frame]:
        with self._cond:
            self._check()
            return self._latest

    def wait_newer(self, than_index: int, timeout: float) -> Optional[Frame]:
        """The newest frame with index > than_index, or None after ``timeout`` seconds."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while True:
                self._check()
                if self._latest is not None and self._latest.index > than_index:
                    return self._latest
                left = deadline - time.perf_counter()
                if left <= 0:
                    return None
                self._cond.wait(left)


class PhoneLink:
    """A ScrcpyLink and its FrameSource that can be opened again in place, so that a broken stream does not end the
    agent (or lose its match state). ``make_link()`` -> an unopened link, ``make_source(link)`` -> an unstarted source."""

    def __init__(self, make_link, make_source=FrameSource):
        self.make_link, self.make_source = make_link, make_source
        self.link = self.src = None

    def open(self) -> "PhoneLink":
        self.link = self.make_link().open()
        self.src = self.make_source(self.link).start()
        return self

    def close(self) -> None:
        src, link, self.src, self.link = self.src, self.link, None, None
        if src is not None:
            src.stop()
        if link is not None:
            link.close()

    def reopen(self, tries: int = 10, wait_s: float = 3.0, sleep=time.sleep) -> None:
        """Close and open again; LinkLost after ``tries`` failures."""
        err: Optional[BaseException] = None
        for _ in range(tries):
            try:
                self.close()
                self.open()
                if self.wait_newer(0, timeout=10) is not None:
                    return
                err = TimeoutError("no frame within 10 s")
            except Exception as e:  # noqa: BLE001 -- adb, socket and server errors alike: try again
                err = e
            sleep(wait_s)
        raise LinkLost(f"phone link not back after {tries} tries: {err}") from err

    def _source(self) -> FrameSource:
        if self.src is None:
            raise LinkLost("the phone link is closed")
        return self.src

    def latest(self) -> Optional[Frame]:
        return self._source().latest()

    def wait_newer(self, than_index: int, timeout: float) -> Optional[Frame]:
        return self._source().wait_newer(than_index, timeout)

    @property
    def stream_size(self) -> Optional[tuple[int, int]]:
        return None if self.src is None else self.src.stream_size

    def send(self, msg: bytes) -> None:
        if self.link is None:
            raise LinkLost("the phone link is closed")
        try:
            self.link.send(msg)
        except OSError as e:
            raise LinkLost("scrcpy control socket failed") from e

    def __enter__(self) -> "PhoneLink":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()
