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
import numpy as np

from pipeline.live import control as C
from pipeline.live import hud as HUD
from pipeline.live import scrcpy_link as L
from pipeline.live import smoke as S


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


# ------------------------------------------------------------------------------------------------------
# HUD reader + smoke test logic, on synthetic frames painted from the profile's own hud spec
# ------------------------------------------------------------------------------------------------------
EMPTY_SLOT = (5, 67, 140)          # measured mean of the empty-slot placeholder


def _frame(profile, elixir=None, w=590, h=1280, card_shade=90, dividers=True, empty_slots=()):
    """A stream-sized frame. elixir=None -> a non-match screen (no tray, no bar)."""
    img = np.full((h, w, 3), 30, np.uint8)
    if elixir is None:
        return img
    hud = profile.raw["hud"]
    ty = int(round(hud["tray"]["y"] * (h - 1)))
    img[ty - 3:ty + 4, :] = hud["tray"]["rgb"]
    b = hud["elixir_bar"]
    by = int(round(b["y"] * (h - 1)))
    x0, x1 = int(round(b["scan_x"][0] * w)), int(round(b["scan_x"][1] * w))
    img[by - 3:by + 4, x0:x1] = b["empty_rgb"]
    end = int(round((b["start_x"] + elixir * b["per_elixir"]) * w))
    if end > x0:
        img[by - 3:by + 4, x0:min(end, x1)] = b["fill_rgb"]
    if dividers:                                   # dark pip separators inside the fill, as on screen
        for k in range(1, 10):
            dx = int(round((b["start_x"] + k * b["per_elixir"]) * w))
            if x0 < dx < min(end, x1) - 1:
                img[by - 3:by + 4, dx] = (150, 20, 160)
    for i, (sx, sy) in enumerate(profile.hand_slots):      # card art stand-in (or the empty placeholder)
        img[int((sy - 0.04) * h):int((sy + 0.04) * h), int((sx - 0.07) * w):int((sx + 0.07) * w)] = (
            EMPTY_SLOT if i in empty_slots else card_shade)
    return img


class HudReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = C.load_device("mi9se_1080x2340")
        cls.reader = HUD.HudReader(cls.profile.raw["hud"])

    def test_reads_elixir_along_the_bar(self):
        for e in (1.5, 3.5, 6.0, 8.0, 9.4):
            with self.subTest(elixir=e):
                r = self.reader.read(_frame(self.profile, e))
                self.assertTrue(r.in_match)
                self.assertAlmostEqual(r.elixir, e, delta=0.15)

    def test_full_and_empty_bar(self):
        self.assertAlmostEqual(self.reader.read(_frame(self.profile, 10.0)).elixir, 10.0, delta=0.15)
        low = self.reader.read(_frame(self.profile, 0.0))      # under the digits: reads the ~1.2 floor
        self.assertTrue(low.in_match)
        self.assertLess(low.elixir, 1.3)

    def test_evolution_badge_over_the_tray_is_still_a_match(self):
        img = _frame(self.profile, 4.0)
        h, w = img.shape[:2]
        ty = int(round(self.profile.raw["hud"]["tray"]["y"] * (h - 1)))
        img[ty - 3:ty + 4, int(0.42 * w):int(0.62 * w)] = (120, 60, 160)     # the purple evo tab
        r = self.reader.read(img)
        self.assertTrue(r.in_match)
        self.assertAlmostEqual(r.elixir, 4.0, delta=0.15)

    def test_empty_slot(self):
        img = _frame(self.profile, 5.0, empty_slots=(0,))
        self.assertTrue(self.reader.slot_empty(img, self.profile.hand_slots[0]))
        self.assertFalse(self.reader.slot_empty(img, self.profile.hand_slots[1]))
        for shade in ((119, 111, 117), (101, 116, 147), (165, 74, 100), (212, 149, 67), (160, 124, 96)):
            with self.subTest(card=shade):                  # measured card means: none reads as empty
                self.assertFalse(self.reader.slot_empty(_frame(self.profile, 5.0, card_shade=shade),
                                                        self.profile.hand_slots[0]))

    def test_not_a_match(self):
        r = self.reader.read(_frame(self.profile, None))
        self.assertFalse(r.in_match)
        self.assertIsNone(r.elixir)

    def test_fill_and_empty_colour_families(self):
        px = np.array([[240, 137, 244], [190, 29, 197], [150, 20, 160], [4, 50, 118], [12, 132, 220], [30, 30, 30]])
        self.assertEqual(HUD.is_fill(px).tolist(), [True, True, True, False, False, False])
        self.assertEqual(HUD.is_empty(px).tolist(), [False, False, False, True, False, False])


class _Frame:
    def __init__(self, image):
        self.image = image


class _FakePhone:
    """FrameSource + Controller stand-in: a play spends 3 elixir, empties the slot for 1 s, then a new card
    (another shade) arrives. ``empty_until`` keeps slot 0 empty at the start."""

    def __init__(self, profile, warp, elixir_seq, match=True, empty_until=-1.0):
        self.profile, self.warp = profile, warp
        self.elixir, self.match, self.shade = elixir_seq, match, 90
        self.t = 0.0
        self.empty_until = empty_until
        self.plays: list[tuple] = []
        self.play_times: list[float] = []

    def latest(self):
        e = self.elixir(self.t) if self.match else None
        if e is not None:                          # each play spends 3; regen continues; capped at 10
            e = min(10.0, max(0.0, e - 3.0 * len(self.plays)))
        empty = (0,) if self.t < self.empty_until else ()
        return _Frame(_frame(self.profile, e, card_shade=self.shade, empty_slots=empty))

    def board_to_frame(self, nx, ny):
        if not (0 <= nx <= 1 and 0 <= ny <= 1):
            raise ValueError("off board")
        return self.warp.board_to_frame(nx, ny)

    def play(self, slot, nx, ny):
        self.board_to_frame(nx, ny)
        if self.t < self.empty_until:
            raise AssertionError("tapped an empty slot")
        self.plays.append((slot, nx, ny))
        self.play_times.append(self.t)
        self.empty_until = self.t + 1.0
        self.shade = 200 if self.shade == 90 else 90
        return (1, 2), (3, 4)

    def now(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = C.load_device("mi9se_1080x2340")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cls.warp = C.device_warp(cls.profile, OC.load_deck("icebow"))
        cls.reader = HUD.HudReader(cls.profile.raw["hud"])

    def _run(self, phone, **kw):
        lines: list[str] = []
        res = S.run_smoke(phone, phone, self.reader, now=phone.now, sleep=phone.sleep, log=lines.append, **kw)
        return res, lines

    def test_plays_confirm_when_elixir_drops_and_card_changes(self):
        phone = _FakePhone(self.profile, self.warp, lambda t: 5.0 + t)   # +1 elixir / s
        res, _ = self._run(phone, plays=3)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(phone.plays, [(0, *S.DEFAULT_AT)] * 3)
        for p in res.plays:
            self.assertGreaterEqual(p.elixir_before, 9.0)
            self.assertTrue(p.elixir_dropped)
            self.assertGreater(p.card_change, 20.0)

    def test_waits_for_a_card_in_the_slot(self):
        phone = _FakePhone(self.profile, self.warp, lambda t: 10.0 + t, empty_until=2.0)
        res, _ = self._run(phone, plays=2)
        self.assertTrue(res.ok, res.reason)
        self.assertGreaterEqual(phone.play_times[0], 2.0)
        self.assertGreaterEqual(phone.play_times[1] - phone.play_times[0], 1.0)
        self.assertTrue(all(p.slot_emptied for p in res.plays))

    def test_one_elixir_card_confirms_by_the_emptied_slot(self):
        phone = _FakePhone(self.profile, self.warp, lambda t: 9.0)
        phone.latest = lambda: _Frame(_frame(self.profile, 9.5, card_shade=phone.shade,
                                             empty_slots=(0,) if phone.t < phone.empty_until else ()))
        res, _ = self._run(phone, plays=1)                    # elixir never moves on the bar
        self.assertTrue(res.ok, res.reason)
        self.assertFalse(res.plays[0].elixir_dropped)
        self.assertTrue(res.plays[0].slot_emptied)

    def test_dry_run_never_taps(self):
        phone = _FakePhone(self.profile, self.warp, lambda t: 10.0)
        res, _ = self._run(phone, plays=2, dry_run=True)
        self.assertTrue(res.ok)
        self.assertEqual(phone.plays, [])

    def test_no_match_means_no_taps(self):
        phone = _FakePhone(self.profile, self.warp, lambda t: 10.0, match=False)
        res, _ = self._run(phone, plays=2, start_timeout_s=5.0)
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "no match seen")
        self.assertEqual(phone.plays, [])

    def test_match_end_stops_before_the_next_play(self):
        phone = _FakePhone(self.profile, self.warp, lambda t: 10.0 if t < 2.0 else None)
        res, _ = self._run(phone, plays=3)
        self.assertFalse(res.ok)
        self.assertIn("match HUD gone", res.reason)
        self.assertEqual(len(phone.plays), 1)

    def test_unconfirmed_play_is_reported(self):
        phone = _FakePhone(self.profile, self.warp, lambda t: 10.0)
        phone.play = lambda slot, nx, ny: ((0, 0), (0, 0))          # a tap that does nothing
        res, _ = self._run(phone, plays=1)
        self.assertFalse(res.ok)
        self.assertFalse(res.plays[0].elixir_dropped)

    def test_off_board_point_is_refused_before_waiting(self):
        phone = _FakePhone(self.profile, self.warp, lambda t: 10.0)
        with self.assertRaises(ValueError):
            self._run(phone, at=(0.5, 1.2))
        with self.assertRaises(ValueError):
            self._run(phone, slot=4)


if __name__ == "__main__":
    unittest.main()
