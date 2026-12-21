"""pipeline/live/opp_plays.py on synthetic screen detections (needs the BuildABot game data under models/)."""
from dataclasses import dataclass

import pytest

from pipeline.live import perception as P

if not (P.SRC / "data" / "game_data.json").is_file():
    pytest.skip("BuildABot game data not downloaded (models/buildabot/src)", allow_module_level=True)

from pipeline.live.opp_plays import LiveOppElixir, ScreenOppPlays  # noqa: E402


@dataclass
class D:
    bab: str
    side: int
    x: float          # tiles here; converted below
    y: float
    score: float = 0.8


def feed(det, frames):
    """frames: [(t, [D(...)])] with tile coordinates -> all plays."""
    out = []
    for t, ds in frames:
        conv = [D(d.bab, d.side, d.x / 18, d.y / 32, d.score) for d in ds]
        out += det.update(t, conv)
    return out


def walk(bab, x, y0, t0, t1, dy=0.6, side=1):
    """One unit walking down the board (towards me) from y0, read every 0.5 s."""
    return [(t0 + 0.5 * i, [D(bab, side, x, y0 + dy * i)]) for i in range(int((t1 - t0) / 0.5) + 1)]


def test_a_walking_hog_is_one_play():
    det = ScreenOppPlays()
    plays = feed(det, walk("hog_rider", 3.5, 12.0, 10.0, 16.0) + [(20.0, [])])
    assert [(p.card, p.cost) for p in plays] == [("hog_rider", 4.0)]


def test_three_skeletons_are_skeletons_and_a_witchs_are_spawns():
    det = ScreenOppPlays()
    sk = [(t, [D("skeleton", 1, 3 + i, 12 + (t - 5)) for i in range(3)]) for t in (5.0, 5.5, 6.0)]
    assert [p.card for p in feed(det, sk + [(8.0, [])])] == ["skeletons"]
    det = ScreenOppPlays()
    witch = walk("witch", 9.0, 10.0, 20.0, 30.0, dy=0.3)
    spawn = [(t, ds + [D("skeleton", 1, 8.0, 11.0 + (t - 25)), D("skeleton", 1, 10.0, 11.0 + (t - 25))])
             for t, ds in witch if t >= 25.0]
    frames = [f for f in witch if f[0] < 25.0] + spawn + [(32.0, [])]
    assert [p.card for p in feed(det, frames)] == ["witch"]


def test_a_track_dropped_for_a_second_is_not_a_second_play():
    det = ScreenOppPlays()
    frames = walk("golem", 9.0, 8.0, 40.0, 44.0, dy=0.25)
    frames += [(44.5, []), (45.0, [])] + walk("golem", 9.0, 10.5, 45.5, 50.0, dy=0.25)
    assert [p.card for p in feed(det, frames + [(55.0, [])])] == ["golem"]


def test_deep_new_bodies_count_only_where_they_may_deploy():
    det = ScreenOppPlays()
    deep = walk("mega_knight", 4.0, 21.0, 30.0, 33.0, dy=0.2)
    assert feed(det, deep + [(36.0, [])]) == []                       # my half, my left princess standing
    det = ScreenOppPlays()
    plays = []
    for t, ds in deep + [(36.0, [])]:
        plays += det.update(t, [D(d.bab, d.side, d.x / 18, d.y / 32) for d in ds], open_lanes=("L",))
    assert [p.card for p in plays] == ["mega_knight"]                 # its pocket is open: a real deploy


def test_counter_charges_and_drops_the_unaffordable():
    oe = LiveOppElixir()
    frames = walk("golem", 9.0, 8.0, 1.0, 4.0, dy=0.25)                # 8 elixir at t=1: start 6 + 0.36 regen
    for t, ds in frames + [(8.0, [])]:
        oe.update(t, [D(d.bab, d.side, d.x / 18, d.y / 32) for d in ds])
    assert len(oe.dropped) == 1 and oe.dropped[0].card == "golem"     # 6.4 + slack 1 < 8: a misread, not a play
    oe = LiveOppElixir()
    e0 = oe.update(10.0, [])
    for t, ds in walk("hog_rider", 3.5, 12.0, 10.0, 13.0) + [(16.0, [])]:
        e = oe.update(t, [D(d.bab, d.side, d.x / 18, d.y / 32) for d in ds])
    assert [p[1] for p in oe.counter.plays] == ["hog_rider"]
    assert e < e0 + 6 * 20 * 0.0178 - 3.9                              # paid 4 out of the 6 s of regen


def test_tower_tracker_rejects_a_low_misread_and_still_calls_real_rubble():
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 3052, 3052, None, 3052, 3052], 0.0)
    tt.update([None, 3052, 3052, None, 3052, 257], 1.0)              # a misread: 2572 read as 257, never confirmed
    for t in (1.5, 2.0, 2.5, 3.0, 3.5):                               # then the right value again (a real misread)
        frac, alive = tt.update([None, 3052, 3052, None, 3052, 2572], t)
    assert abs(frac[5] - 2572 / 3052) < 1e-6 and alive[5]            # the 257 was never taken
    for t, v in ((4.0, 2100), (4.5, 1200), (5.0, 700), (5.5, 300)):   # a real fall, steps under BIG_DROP
        frac, alive = tt.update([None, 3052, 3052, None, 3052, v], t)
    for t in (6.0, 6.5, 7.0, 7.5, 8.0):                               # then rubble: no number for 2 s
        frac, alive = tt.update([None] * 6, t)
    assert frac[5] == 0.0 and not alive[5]
    tt.update([None, 3052, 3052, None, 3052, 300], 8.5)               # a late reading of the old value
    frac, alive = tt.update([None, 3052, 3052, None, 3052, 300], 9.0)
    frac, alive = tt.update([None, 3052, 3052, None, 3052, 300], 9.6)
    assert abs(frac[5] - 300 / 3052) < 1e-6                           # held 1 s: the rubble call is undone


def test_opp_cycle_locks_the_deck_and_tracks_the_hand():
    from pipeline.live.opp_plays import OppCycle
    c = OppCycle()
    deck = ["hog_rider", "musketeer", "cannon", "ice_golem", "ice_spirit", "skeletons", "fireball", "the_log"]
    for i, card in enumerate(deck):
        c.play(float(i), card)
    s = c.state()
    assert s["complete"] and sorted(s["deck"]) == sorted(deck)
    assert s["last4"] == deck[4:] and s["in_hand"] == sorted(deck[:4]) and s["next_in"] == "ice_spirit"
    c.play(9.0, "hog_rider")
    c.play(10.0, "goblin_gang")                                       # a one-off misread past 8 distinct cards
    s = c.state()
    assert "goblin_gang" not in s["deck"] and s["last4"][-1] is None
    assert set(s["in_hand"]) >= {"musketeer", "cannon", "ice_golem"}  # the unknown play widens the hand


def test_lead_moves_an_enemy_along_its_velocity_and_caps_the_speed():
    from types import SimpleNamespace
    import numpy as np
    from pipeline.live.agent import LivePolicy
    from pipeline.live.perception import Detection
    pol = LivePolicy.__new__(LivePolicy)                          # lead() needs only these two fields
    pol.lead_s, pol.prev_enemy = 0.7, []
    r0 = SimpleNamespace(t_sec=10.0, units=[Detection("hog_rider", 1, 3.5 / 18, 14.0 / 32, 0.9, "hog_rider")])
    assert pol.lead(r0)["moved"] == 0                             # first sighting: no velocity
    r1 = SimpleNamespace(t_sec=10.5, units=[Detection("hog_rider", 1, 3.5 / 18, 15.0 / 32, 0.9, "hog_rider")])
    pol.lead(r1)
    assert abs(r1.units[0].y * 32 - (15.0 + 2.0 * 0.7)) < 1e-6     # 2 tiles/s down the board, 0.7 s ahead
    r2 = SimpleNamespace(t_sec=11.0, units=[Detection("hog_rider", 1, 3.5 / 18, 16.9 / 32, 0.9, "hog_rider")])
    pol.lead(r2)                                                   # measured 15.0 -> 16.9: 3.8 tiles/s, capped at 3
    assert abs(r2.units[0].y * 32 - (16.9 + 3.0 * 0.7)) < 1e-6
    mine = SimpleNamespace(t_sec=11.5, units=[Detection("knight", 0, 0.5, 0.7, 0.9, "knight")])
    pol.lead(mine)
    assert (mine.units[0].x, mine.units[0].y) == (0.5, 0.7)         # my units are never moved


def test_tower_tracker_ignores_a_dropped_digit_that_alternates():
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 3052, 3052, None, 3052, 2761], 0.0)
    t = 1.0
    for v in [276, 2726, 276, 2726, None, 276, 2726]:                 # match 6: "2726" read as "276" every other frame
        frac, _ = tt.update([None, 3052, 3052, None, 3052, v], t)
        t += 0.5
    assert abs(frac[5] - 2726 / 2761) < 1e-6                         # max = first reading; never took 276
    for v in [1500, 1490]:                                            # a real big drop: two readings agree
        frac, _ = tt.update([None, 3052, 3052, None, 3052, v], t)
        t += 0.5
    assert abs(frac[5] - 1490 / 2761) < 1e-6


def test_match_clock_is_continuous_between_timer_changes():
    from pipeline.live.agent import MatchClock
    c = MatchClock()
    assert c(64.0, 100.0) == 63.0                                    # the timer just turned: 63 s have passed
    assert abs(c(64.0, 100.4) - 63.4) < 1e-9
    assert c(64.0, 101.7) == 64.0                                    # capped at the shown second
    assert c(65.0, 101.8) == 64.0


def test_snap_tap_uses_tile_centres_and_tesla_corners():
    from pipeline.live.agent import snap_tap
    x, y = snap_tap("x_bow", 2.75 / 18, 19.75 / 32)
    assert (round(x * 18, 6), round(y * 32, 6)) == (2.5, 19.5)
    x, y = snap_tap("tesla", 8.75 / 18, 20.75 / 32)
    assert (round(x * 18, 6), round(y * 32, 6)) == (9.0, 21.0)


def test_tower_tracker_a_big_fall_then_rubble_is_destroyed():
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 2534, 2534, None, 3052, 3052], 0.0)
    tt.update([None, 2028, 2534, None, 3052, 3052], 1.0)
    tt.update([None, None, 2534, None, 3052, 3052], 1.5)
    tt.update([None, 647, 2534, None, 3052, 3052], 2.0)            # a drop > 1000, never confirmed by a reading
    for t in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0):                         # then rubble (match 1, my left princess)
        frac, alive = tt.update([None, None, 2534, None, 3052, 3052], t)
    assert frac[1] == 0.0 and not alive[1]
    frac, _ = tt.update([None, 2534, 2534, None, 3052, 23534], 6.0)  # an impossible reading is ignored
    assert frac[5] == 1.0


def test_three_minions_over_reads_sharing_a_timer_second_are_minions():
    det = ScreenOppPlays()
    frames = []
    for k in range(8):
        t = 30.0 + (k // 2)                                         # the timer shows one value for two reads
        frames.append((t, [D("minion", 1, 8.0 + i, 10.0 + 0.4 * k) for i in range(3)]))
    frames.append((36.0, []))
    plays = feed(det, frames)
    assert [p.card for p in plays] == ["minions"] and plays[0].n_bodies == 3


def test_log_guard_needs_an_enemy_ground_unit_in_the_path():
    from pipeline.live.agent import log_has_target
    from pipeline.live.perception import Detection, game_data
    fly = {u: bool(v.get("flying")) for u, v in game_data()["units"].items()}
    tx, ty = 3.5, 17.5
    minions = [Detection("minions", 1, (3 + i * 0.5) / 18, 15.0 / 32, 0.8, "minion") for i in range(3)]
    assert not log_has_target(minions, tx, ty, fly)                    # air only: the Log cannot hit them
    goblins = [Detection("goblins", 1, 3.0 / 18, 12.0 / 32, 0.8, "goblin")]
    assert log_has_target(goblins, tx, ty, fly)
    assert not log_has_target([Detection("goblins", 1, 9.0 / 18, 12.0 / 32, 0.8, "goblin")], tx, ty, fly)  # other lane
    assert not log_has_target([Detection("goblins", 0, 3.0 / 18, 12.0 / 32, 0.8, "goblin")], tx, ty, fly)  # mine
    assert not log_has_target([], tx, ty, fly)


def test_tower_tracker_ignores_dropped_digit_king_reads():
    """auto23 (2026-12-21): the enemy king read 484 (true 4824) for whole matches and the policy saw it at 10%."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    full = [None, 3052, 3052, None, 3052, 3052]
    tt.update(full, 0.0)
    for k in range(1, 6):                              # first king read ever is the misread
        frac, alive = tt.update([None, 3052, 3052, 484, 3052, 3052], k * 0.5)
    assert frac[3] == 1.0 and alive[3]
    tt.update([None, 3052, 3052, 4824, 3052, 3052], 3.0)
    for k in range(7, 12):                             # read right once, then the misread repeats
        frac, alive = tt.update([None, 3052, 3052, 484, 3052, 3052], k * 0.5)
    assert frac[3] == 1.0


def test_tower_tracker_dropped_digit_does_not_fake_rubble():
    """Review 2026-12-21: 3052, 2726, 276, then digits covered for 3 s marked a live princess destroyed."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 3052, 3052, None, 3052, 3052], 0.0)
    tt.update([None, 2726, 3052, None, 3052, 3052], 0.5)
    tt.update([None, 276, 3052, None, 3052, 3052], 1.0)
    for k in range(3, 10):
        frac, alive = tt.update([None, None, 3052, None, 3052, 3052], k * 0.5)
    assert alive[1] and frac[1] > 0.8


def test_tower_tracker_real_drop_then_dropped_digit():
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 3052, 3052, None, 3052, 3052], 0.0)
    tt.update([None, 1900, 3052, None, 3052, 3052], 0.5)   # a real big drop, pending
    frac, _ = tt.update([None, 190, 3052, None, 3052, 3052], 1.0)   # misread of the new value: not a confirmation
    assert frac[1] > 0.5


def test_dropped_digit_rule():
    from pipeline.live.agent import TowerTracker as T
    assert T.dropped_digit(484, 4824) and T.dropped_digit(276, 2726) and T.dropped_digit(300, 3000)
    assert not T.dropped_digit(2400, 4824) and not T.dropped_digit(4824, 4824) and not T.dropped_digit(48, 4824)
