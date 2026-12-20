"""Opt-in device test for the live bridge: a real phone over adb, the scrcpy server, PyAV decode.

    CLASHAI_LIVE_DEVICE=1 python -m pytest -q pipeline/tests/test_live_device.py

Needs a connected device with USB debugging, adb on PATH (or ADB=), the scrcpy 5.1 server (SCRCPY_SERVER=
or the default path in pipeline/live/scrcpy_link.py) and PyAV. It only READS the screen: no touch is sent,
so it is safe on any screen, in or out of a match. Skipped everywhere else, CI included.
"""
from __future__ import annotations

import os
import unittest

import pytest

if os.environ.get("CLASHAI_LIVE_DEVICE") != "1":
    pytest.skip("set CLASHAI_LIVE_DEVICE=1 with a phone connected", allow_module_level=True)
pytest.importorskip("av")

from pipeline.live.capture import FrameSource  # noqa: E402
from pipeline.live.control import load_device  # noqa: E402
from pipeline.live.scrcpy_link import ScrcpyLink  # noqa: E402


class LiveDeviceTests(unittest.TestCase):
    def test_stream_decodes_frames_of_the_profile_aspect(self):
        profile = load_device(os.environ.get("CLASHAI_DEVICE", "mi9se_1080x2340"))
        with ScrcpyLink(max_size=1280, control=False) as link:
            src = FrameSource(link).start()
            try:
                f = src.wait_newer(0, timeout=10)
                self.assertIsNotNone(f, "no frame within 10 s")
                w, h = f.size
                self.assertEqual(f.image.shape, (h, w, 3))
                self.assertEqual(src.stream_size, (w, h))
                self.assertEqual(max(w, h), 1280)
                self.assertAlmostEqual(w / h, profile.width / profile.height, delta=0.01)
                self.assertLess(f.decode_ms, 50.0)
            finally:
                src.stop()


if __name__ == "__main__":
    unittest.main()
