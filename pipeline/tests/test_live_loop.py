"""run_live itself, on a scripted phone: fake clock, link, reader and policy; the real loop, menu gate and trackers."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import pipeline.live.agent as A
import pipeline.live.barrel as B
import pipeline.live.capture as C
import pipeline.live.control as K
import pipeline.live.foreground as F
import pipeline.live.menus as M
import pipeline.live.opp_plays as O
import pipeline.live.perception as P
import pipeline.live.scrcpy_link as SL
import pipeline.live.spells as SP

IMG = np.zeros((1280, 720, 3), np.uint8)
FULL = [None, 2534, 2534, None, 3052, 3052]
HAND = ["knight", "tesla", "archers", "the_log"]


class End(Exception):
    pass


def play(monkeypatch, tmp_path, script, t_end, *args, frozen=None, lost_at=None, wants=lambda t: False):
    """``script(t)`` -> ('battle', t_sec[, tower_hp]) | a menus.screen name, at host second ``t``. ``frozen``: (from, to)
    with no new video frame; ``lost_at``: the stream breaks once there. -> (exit code, log events, taps, info)"""
    now = [0.0]
    clock = SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0], perf_counter=lambda: now[0],
                            sleep=lambda d: now.__setitem__(0, now[0] + max(d, 0.001)))
    taps, info, broke = [], {"opens": 0, "new_matches": 0, "towers": []}, [False]

    class Src:
        stream_size = (720, 1280)

        def __init__(self, link):
            info["opens"] += 1
            self.born = now[0]

        def start(self):
            return self

        def stop(self):
            pass

        def wait_newer(self, i, timeout=0):
            return self.latest()

        def latest(self):
            t = now[0]
            if t > t_end:
                raise End()
            if lost_at is not None and t >= lost_at and not broke[0]:
                broke[0] = True
                raise C.LinkLost("socket closed")
            if frozen and frozen[0] <= t < frozen[1] and self.born < frozen[0]:
                t = frozen[0]
            return C.Frame(IMG, int(t * 10) + 1, t, 0, 0.0)

    class Reader:
        units, key_of, _last_cards = [], {}, None

        def __init__(self, deck):
            pass

        def read(self, img, standing=None):
            what = script(now[0])
            if isinstance(what, str):
                return P.Reads(False, None, 0.0, None, None, [None] * 4, [False] * 4, None, [None] * 6)
            return P.Reads(True, "x", 1.0, float(what[1]), 5, list(HAND), [True] * 4, "fireball",
                           list(what[2] if len(what) > 2 else FULL))

        def read_cards(self, ref):
            return [None] + HAND[1:], [False] * 4, "fireball"

        def reset_towers(self):
            pass

    class Policy:
        slot_of_bab = {k: i for i, k in enumerate(A.XBOW30_BAB)}

        def __init__(self, *a, **k):
            self.done, self._pending = [], []

        def new_match(self):
            info["new_matches"] += 1
            self.done = []

        own_fix = lead = confirm = lambda self, *a: None
        coast = show_own = lambda self, *a, **k: 0

        def decide(self, r, frac, alive, oe, barrel=None):
            info["towers"].append((now[0], alive))
            if wants(now[0]):
                return dict(play=True, slot=2, card="knight", hand_pos=0, x=.5, y=.7, tap=[.5, .7], tick=0, p_gate=1.0)
            return dict(play=False, why="gate", p_gate=0.0)

    class Link:
        def __init__(self, **k):
            pass

        def open(self):
            return self

        def close(self):
            pass

    class Ctl:
        def __init__(self, *a):
            pass

        def tap_frame(self, x, y):
            taps.append((now[0], "menu"))

        def play(self, pos, x, y):
            taps.append((now[0], "card"))
            return (0, 0), (0, 0)

    fg = SimpleNamespace(pkg=F.OFFICIAL_PKG, official=lambda: True)
    for obj, name, val in ((A, "time", clock), (A, "LivePolicy", Policy), (P, "Perception", Reader), (P, "to_ref", lambda i: i),
                           (C, "FrameSource", Src), (SL, "ScrcpyLink", Link), (SL, "find_adb", lambda: "adb"),
                           (K, "Controller", Ctl), (K, "device_warp", lambda *a: None),
                           (F, "ForegroundWatch", lambda adb: SimpleNamespace(start=lambda: fg)),
                           (O, "LiveOppElixir", lambda: SimpleNamespace(
                               reset=lambda: None, update=lambda *a: 5.0, detector=SimpleNamespace(plays=[]),
                               cycle=SimpleNamespace(state=lambda: {}))),
                           (SP, "SpellInference", lambda: SimpleNamespace(reset=lambda: None, update=lambda *a: [])),
                           (B, "BarrelWatch", lambda **k: None),
                           (M, "screen", lambda img: script(now[0]) if isinstance(script(now[0]), str) else "other"),
                           (M, "frozen_result", lambda img, el: False), (M, "ok_button", lambda img: (.6, .9))):
        monkeypatch.setattr(obj, name, val)
    log = tmp_path / "log.jsonl"
    try:
        rc = A.main(["--log", str(log), "--no-name-fix", "--no-barrel-watch", *args])
    except End:
        rc = "running"
    return rc, [json.loads(x) for x in log.read_text().splitlines()], taps, info


def names(events):
    return [e["event"] for e in events if "event" in e]


def test_a_hidden_timer_does_not_end_the_match(monkeypatch, tmp_path):
    """Review 2026-12-22 (A8): 8 s without a timer ended the match, forgot everything and, with --matches 1, the run."""
    script = lambda t: "other" if 50 <= t < 75 else ("battle", t)
    rc, ev, _, info = play(monkeypatch, tmp_path, script, 120.0)
    assert rc == "running" and names(ev) == ["match_start"] and info["new_matches"] == 1


def test_the_result_screen_ends_it(monkeypatch, tmp_path):
    rc, ev, _, _ = play(monkeypatch, tmp_path, lambda t: ("battle", t) if t < 50 else "result", 120.0)
    assert rc == 0 and names(ev) == ["match_start", "match_end"]


def test_no_timer_and_no_end_screen_for_a_minute_ends_it(monkeypatch, tmp_path):
    rc, ev, _, _ = play(monkeypatch, tmp_path, lambda t: ("battle", t) if t < 50 else "other", 150.0)
    assert rc == 0 and "no timer" in ev[-1]["why"]


def test_a_clock_that_starts_again_is_a_new_match(monkeypatch, tmp_path):
    script = lambda t: ("battle", 100 + t) if t < 50 else "other" if t < 60 else ("battle", t - 58)
    rc, ev, _, info = play(monkeypatch, tmp_path, script, 90.0, "--matches", "0")
    assert names(ev) == ["match_start", "match_end", "match_start"] and info["new_matches"] == 2


def test_the_last_match_clears_its_screens_before_the_run_ends(monkeypatch, tmp_path):
    script = lambda t: ("battle", t) if t < 50 else "result" if t < 58 else "menu"
    rc, ev, taps, _ = play(monkeypatch, tmp_path, script, 150.0, "--auto-queue", "--matches", "1")
    assert rc == 0 and [e["tap"] for e in ev if e.get("event") == "nav"][:2] == ["gift box", "OK"]
    assert "Battle" not in [e.get("tap") for e in ev]


@pytest.mark.parametrize("scr", ["gift_add", "gift_close", "result"])
def test_a_popup_on_the_menu_is_not_tapped(monkeypatch, tmp_path, scr):
    """A7: a button of the right colour at the right place was tapped on any screen, 14 times in 20 s."""
    script = lambda t: "menu" if t < 3 else scr
    _, _, taps, _ = play(monkeypatch, tmp_path, script, 60.0, "--auto-queue")
    assert len(taps) == 1                                    # the Battle tap


def test_a_menu_that_never_starts_a_battle_stops_the_taps(monkeypatch, tmp_path):
    _, ev, taps, _ = play(monkeypatch, tmp_path, lambda t: "menu", 200.0, "--auto-queue")
    assert len(taps) == M.NavGate.CAPS["Battle"] and names(ev)[-1] == "nav_stopped"
    assert list(tmp_path.glob("*.png"))


def test_frozen_video_gets_no_taps_and_a_new_link(monkeypatch, tmp_path):
    """A8: 64 taps in 60 s on a stale picture, no warning."""
    script = lambda t: ("battle", t)
    _, ev, taps, info = play(monkeypatch, tmp_path, script, 80.0, frozen=(40.0, 70.0), wants=lambda t: t > 41)
    assert not [t for t, _ in taps if 42.6 < t < 48] and [t for t, _ in taps if t > 55]
    assert info["opens"] == 2 and "link_lost" in names(ev) and info["new_matches"] == 1


def test_a_broken_stream_is_reopened_with_the_match_state(monkeypatch, tmp_path):
    rc, ev, _, info = play(monkeypatch, tmp_path, lambda t: ("battle", t), 80.0, lost_at=40.0)
    assert rc == "running" and info["opens"] == 2 and info["new_matches"] == 1


def test_joined_midway_an_unread_princess_is_down(monkeypatch, tmp_path):
    hp = [None, 2534, 2534, None, None, 3052]
    _, _, _, info = play(monkeypatch, tmp_path, lambda t: ("battle", 100 + t, hp), 40.0)
    assert info["towers"][0][1][4] and not info["towers"][-1][1][4]
    _, _, _, info = play(monkeypatch, tmp_path, lambda t: ("battle", 1 + t, hp), 40.0)
    assert info["towers"][-1][1][4]                          # seen from the start: standing, just not read


def test_one_misread_timer_does_not_start_a_new_match(monkeypatch, tmp_path):
    """Review 2026-12-24: 2:40 read once as 0:40 made the next three good reads look like a new match, and --matches 1 stopped mid-battle."""
    for bad_at in (5.0, 60.0):
        script = lambda t: ("battle", 140 + t / 100 if bad_at <= t < bad_at + .4 else t)
        rc, ev, _, info = play(monkeypatch, tmp_path / str(bad_at), script, 90.0) if (tmp_path / str(bad_at)).mkdir() is None else None
        assert rc == "running" and info["new_matches"] == 1, bad_at


def test_a_play_cut_off_by_a_lost_link_is_settled_after_the_reopen(monkeypatch, tmp_path):
    """Review 2026-12-24: the tap was forgotten: no log line, and the guards could answer the same threat twice. Here the card is still in the hand."""
    go = lambda name, end, **k: play(monkeypatch, [tmp_path / name, (tmp_path / name).mkdir()][0], lambda t: ("battle", t), end, wants=lambda t: 39.5 < t < 40.4, **k)
    tap = [t for t, k in go("a", 45.0)[2] if k == "card"][0]
    rc, ev, taps, _ = go("b", 60.0, lost_at=tap + 0.05)
    cut = [e for e in ev if e.get("link_lost")]
    assert (tap, "card") in taps and len(cut) == 1 and cut[0]["accepted"] is False and cut[0]["decision"]["card"] == "knight"
