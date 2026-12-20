"""Offline tests for the live bridge (pipeline/live): scrcpy wire format, device geometry, play -> taps.

    python -m pytest -q pipeline/tests/test_live_bridge.py

No device, no PyAV: the byte layouts are checked against scrcpy 5.1's own serialization test vectors
(app/tests/test_control_msg_serialize.c) and doc/develop.md, and the geometry against the measured
calibration in pipeline/live/devices/mi9se_1080x2340.yaml. The device round trip is
test_live_device.py (opt-in).
"""
from __future__ import annotations

import struct
import unittest
import warnings

from pipeline import obs_contract as OC
from pipeline.live import control as C
from pipeline.live import scrcpy_link as L


class WireFormatTests(unittest.TestCase):
    def test_touch_message_matches_scrcpy_test_vector(self):
        got = L.touch_msg(L.ACTION_DOWN, 100, 200, 1080, 1920, pointer_id=0x1234567887654321,
                          pressure=1.0, action_button=1, buttons=1)
        expected = bytes([
            0x02, 0x00,
            0x12, 0x34, 0x56, 0x78, 0x87, 0x65, 0x43, 0x21,
            0x00, 0x00, 0x00, 0x64, 0x00, 0x00, 0x00, 0xc8,
            0x04, 0x38, 0x07, 0x80,
            0xff, 0xff,
            0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x01,
        ])
        self.assertEqual(got, expected)

    def test_keycode_message_matches_scrcpy_test_vector(self):
        got = L.keycode_msg(L.ACTION_UP, 0x42, repeat=5, metastate=0x41)
        self.assertEqual(got, bytes([0x00, 0x01, 0, 0, 0, 0x42, 0, 0, 0, 5, 0, 0, 0, 0x41]))

    def test_finger_touch_defaults(self):
        down = L.touch_msg(L.ACTION_DOWN, 10, 20, 590, 1280)
        up = L.touch_msg(L.ACTION_UP, 10, 20, 590, 1280)
        self.assertEqual(struct.unpack(">q", down[2:10])[0], L.POINTER_ID_GENERIC_FINGER)
        self.assertEqual(down[22:24], b"\xff\xff")      # pressed
        self.assertEqual(up[22:24], b"\x00\x00")        # released
        self.assertEqual(down[24:], bytes(8))           # no mouse buttons for a finger

    def test_touch_outside_stream_is_refused(self):
        for x, y in [(-1, 5), (590, 5), (5, 1280)]:
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                L.touch_msg(L.ACTION_DOWN, x, y, 590, 1280)

    def _stream(self, *chunks: bytes):
        buf = bytearray(b"".join(chunks))

        def recv_exact(n):
            if len(buf) < n:
                raise EOFError
            out = bytes(buf[:n])
            del buf[:n]
            return out
        return recv_exact

    def test_stream_parses_session_config_and_media_packets(self):
        session = struct.pack(">III", 0x80000000, 590, 1280)
        config = struct.pack(">QI", L.PACKET_FLAG_CONFIG, 3) + b"SPS"
        key = struct.pack(">QI", L.PACKET_FLAG_KEY_FRAME | 123456, 4) + b"IDR!"
        delta = struct.pack(">QI", 140123, 2) + b"P!"
        rx = self._stream(session, config, key, delta)
        self.assertEqual(L.read_stream_item(rx), L.Session(590, 1280, False))
        self.assertEqual(L.read_stream_item(rx), L.MediaPacket(b"SPS", None, True, False))
        self.assertEqual(L.read_stream_item(rx), L.MediaPacket(b"IDR!", 123456, False, True))
        self.assertEqual(L.read_stream_item(rx), L.MediaPacket(b"P!", 140123, False, False))

    def test_session_client_resized_flag(self):
        self.assertEqual(L.parse_header(struct.pack(">III", 0x80000001, 1, 2)), L.Session(1, 2, True))

    def test_device_name(self):
        self.assertEqual(L.parse_device_name(b"Mi 9 SE" + bytes(57)), "Mi 9 SE")
        with self.assertRaises(ValueError):
            L.parse_device_name(b"short")

    def test_server_args(self):
        a = L.server_args(0xabcd, max_size=1280, video_bit_rate=8_000_000)
        self.assertEqual(a[:4], ["app_process", "/", "com.genymobile.scrcpy.Server", L.SCRCPY_VERSION])
        for want in ("scid=0000abcd", "tunnel_forward=true", "audio=false", "control=true", "max_size=1280",
                     "video_codec=h264"):
            self.assertIn(want, a)

    def test_server_pattern_matches_only_this_scid(self):
        import re
        pat = L.server_pattern(0x0d560ea8)
        self.assertTrue(re.search(pat, "app_process / com.genymobile.scrcpy.Server 5.1 scid=0d560ea8 x"))
        self.assertFalse(re.search(pat, "scid=0d560ea9"))
        self.assertFalse(re.search(pat, f"sh -c pkill -f {pat}"))       # never the shell running pkill


# measured grid (pipeline/live/devices/mi9se_1080x2340.yaml header)
TW, TH, X0, Y0, W, H = 57.3, 46.35, 24.0, 262.8, 1080, 2340


def _px(tx, ty):
    """Tile coordinates from the left wall / the ENEMY back wall -> screen pixels on the Mi 9 SE."""
    return X0 + tx * TW, Y0 + ty * TH


class DeviceGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = C.load_device("mi9se_1080x2340")
        cls.deck = OC.load_deck("icebow")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)     # an uncalibrated warp would warn
            cls.warp = C.device_warp(cls.profile, cls.deck)

    def test_profile_loads(self):
        self.assertEqual((self.profile.width, self.profile.height), (1080, 2340))
        self.assertEqual(len(self.profile.hand_slots), 4)

    def test_warp_is_the_measured_affine_grid(self):
        # every board tile centre, through BoardWarp, lands within 1 px of the measured grid
        for tx in range(18):
            for ty in range(32):
                nx, ny = (tx + 0.5) / 18, (ty + 0.5) / 32
                fx, fy = self.warp.board_to_frame(nx, ny)
                ex, ey = _px(tx + 0.5, ty + 0.5)
                self.assertAlmostEqual(fx * W, ex, delta=1.0, msg=f"x at tile {(tx, ty)}")
                self.assertAlmostEqual(fy * H, ey, delta=1.0, msg=f"y at tile {(tx, ty)}")

    def test_tower_anchors_are_footprint_centres(self):
        # obs_contract's board facts -> the measured pixel centres of the tower footprints
        cases = {(OC.KING_X, OC.MY_KING_Y): _px(9, 29), (OC.PRINCESS_X_L, OC.MY_PRINCESS_Y): _px(3.5, 25.5),
                 (OC.PRINCESS_X_R, OC.OPP_PRINCESS_Y): _px(14.5, 6.5), (OC.KING_X, OC.OPP_KING_Y): _px(9, 3)}
        for (nx, ny), (ex, ey) in cases.items():
            fx, fy = self.warp.board_to_frame(nx, ny)
            self.assertAlmostEqual(fx * W, ex, delta=1.0)
            self.assertAlmostEqual(fy * H, ey, delta=1.0)

    def test_warp_round_trips(self):
        for i in range(11):
            for j in range(11):
                nx, ny = i / 10, j / 10
                rx, ry = self.warp.frame_to_board(*self.warp.board_to_frame(nx, ny))
                self.assertAlmostEqual(rx, nx, delta=1e-6)
                self.assertAlmostEqual(ry, ny, delta=1e-6)

    def test_hand_slots_sit_below_the_board(self):
        bottom = self.warp.board_to_frame(0.5, 1.0)[1]
        for x, y in self.profile.hand_slots:
            self.assertGreater(y, bottom + 0.05)
        xs = [x for x, _ in self.profile.hand_slots]
        self.assertEqual(xs, sorted(xs))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.profile = C.load_device("mi9se_1080x2340")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.warp = C.device_warp(self.profile, OC.load_deck("icebow"))
        self.sent: list[bytes] = []
        self.slept: list[float] = []
        self.size = (590, 1280)
        self.ctl = C.Controller(self.sent.append, lambda: self.size, self.profile, self.warp,
                                sleep=self.slept.append)

    @staticmethod
    def _decode(msg):
        t, action, _pid, x, y, w, h = struct.unpack(">BBqiiHH", msg[:22])
        return t, action, x, y, w, h

    def test_play_taps_the_slot_then_the_tile(self):
        card, tile = self.ctl.play(2, OC.KING_X, OC.MY_PRINCESS_Y)
        self.assertEqual([self._decode(m)[:2] for m in self.sent],
                         [(2, 0), (2, 1), (2, 0), (2, 1)])          # down/up on the card, down/up on the tile
        sx, sy = self.profile.hand_slots[2]
        self.assertEqual(card, (round(sx * 590), round(sy * 1280)))
        ex, ey = _px(9, 25.5)
        self.assertAlmostEqual(tile[0], ex * 590 / W, delta=1.0)
        self.assertAlmostEqual(tile[1], ey * 1280 / H, delta=1.0)
        for m in self.sent:
            self.assertEqual(self._decode(m)[4:], (590, 1280))       # expressed in the stream size
        self.assertEqual(self.slept, [self.ctl.hold_s, self.ctl.select_delay_s, self.ctl.hold_s])

    def test_bad_plays_send_nothing(self):
        for args in [(4, 0.5, 0.8), (-1, 0.5, 0.8), (0, 1.2, 0.8), (0, 0.5, -0.1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.ctl.play(*args)
        self.assertEqual(self.sent, [])

    def test_no_session_or_wrong_aspect_refuses_to_tap(self):
        self.size = None
        with self.assertRaises(RuntimeError):
            self.ctl.tap_frame(0.5, 0.5)
        self.size = (1280, 590)                                      # rotated
        with self.assertRaises(ValueError):
            self.ctl.tap_frame(0.5, 0.5)
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
