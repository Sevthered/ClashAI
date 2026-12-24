"""pipeline.live.duel on two scripted phones (no phone, no models): the plan, its timing, its geometry and the official-client gate."""
from types import SimpleNamespace as N

import pytest

from pipeline.live import duel as U
from pipeline.live import foreground as F

ATT = ["hog_rider", "zap", "the_log", "arrows"]
U_ = lambda bab, side, col, row: N(bab=bab, side=side, x=col / 18, y=1 - row / 32)


def reads(hand, units=(), hp=3052, ready=True):
    return N(hand=list(hand), ready=[ready] * 4, units=list(units), tower_hp=[None, hp, 3052, None, 3052, 3052], in_battle=True)


def make(tests):
    return U.Duel(U.parse_play("hog_rider@3,17"), [U.parse_play(t) for t in tests], frozenset(["zap", "the_log", "arrows"]), frozenset(["the_log", "fireball"]))


def run(d, script, t_end, dt=0.05):
    out, t = [], 0.0
    while t < t_end:
        out += [(round(t, 2), *p) for p in d.step(t, *script(t, d))]; t += dt
    return out


def test_parse_and_geometry():
    assert U.parse_play("none") is None and U.parse_play("tesla@8,11+1.5") == U.Play("tesla", 8, 11, 1.5)
    with pytest.raises(ValueError):
        U.parse_play("tesla@18,3")
    x, y = U.board_point("hog_rider", 3, 17)                              # defender frame: left bridge, first row beyond the river
    assert (x * 18, y * 32) == pytest.approx((3.5, 14.5))
    x, y = U.board_point("hog_rider", 3, 17, mirrored=True)               # the attacker sees the same tile on the right, on its own side
    assert (x * 18, y * 32) == pytest.approx((14.5, 17.5))
    from pipeline.live.agent import CORNER_TAP_DX
    x, y = U.board_point("tesla", 8, 11)                                  # a corner card: the corner itself plus the known tap offset
    assert (x * 18, y * 32) == pytest.approx((8 + CORNER_TAP_DX, 21))


def test_a_trial_answers_after_the_delay_and_measures_the_damage():
    d = make(["tesla@8,11+1.0", "none"])

    def script(t, d):
        if d.state == "prepare":
            return reads(ATT), reads(["tesla", "the_log", "knight", "archers"], hp=3052 if not d.done else 2418)
        age = t - d.t0
        hog = [U_("hog_rider", 1, 3.5, 17.5 - 2 * age)] if .3 < age < 5 else []
        tesla = [U_("tesla", 0, 8, 11)] if age > 2.3 else []
        return reads(ATT), reads(["tesla", "the_log", "knight", "archers"], hog + tesla, hp=3052 if age < 4 else 2418)
    p = run(d, script, 9.5)
    attack, answer = p[0], p[1]
    assert attack[1:3] == ("A", "hog_rider") and attack[0] >= U.CLEAR_S and answer[1:3] == ("D", "tesla")
    assert answer[0] - attack[0] == pytest.approx(1.0, abs=.06)
    r = d.done[0]
    assert r["valid"] and r["damage"] == 634 and r["own_first_seen"] == pytest.approx(2.35, abs=.1)
    assert d.test is None                                                 # the next trial is the undefended one


def test_waits_for_an_empty_board_and_cycles_only_spells():
    d = make(["tesla@8,11"])
    busy = lambda t, d: (reads(["hog_rider", "zap", "the_log", "arrows"]), reads(["knight", "fireball", "archers", "the_log"], [U_("skeleton", 0, 9, 5)]))
    p = run(d, busy, 4)
    assert d.state == "prepare" and p and all(q[1] == "D" and q[2] in ("fireball", "the_log") for q in p)      # Hog in hand: A casts nothing
    assert min(b[0] - a[0] for a, b in zip(p, p[1:])) >= U.CYCLE_GAP_S - .05


def test_a_late_answer_is_not_valid():
    d = make(["tesla@8,11+0.5"])

    def script(t, d):
        late = d.state == "watch" and t - d.t0 < 1.5
        hog = [U_("hog_rider", 1, 3.5, 12)] if d.state == "watch" and t - d.t0 < 5 else []
        return reads(ATT), reads([None if late else "tesla", "the_log", "knight", "archers"], hog)
    run(d, script, 9.5)
    assert d.done and not d.done[0]["valid"]


def test_decks_that_would_get_stuck_are_refused():
    ok = ["hog_rider", "zap", "the_log", "arrows", "fireball", "poison", "rocket", "tornado"]
    assert "zap" in U.check_deck("a", ok, {"hog_rider"}) and "hog_rider" not in U.check_deck("a", ok, {"hog_rider"})
    with pytest.raises(ValueError, match="more spells"):
        U.check_deck("a", ["hog_rider", "knight", "archers", "giant", "musketeer", "zap", "the_log", "arrows"], {"hog_rider"})


def test_foreground_watch_asks_the_right_phone(monkeypatch):
    calls = []
    monkeypatch.setattr(F.subprocess, "run", lambda cmd, **k: calls.append(cmd) or N(stdout="mCurrentFocus=Window{1 u0 com.other.game/x}"))
    assert F.foreground_package("adb", serial="B") == "com.other.game" and calls[-1][:3] == ["adb", "-s", "B"]
    F.foreground_package("adb"); assert calls[-1][:2] == ["adb", "shell"]
