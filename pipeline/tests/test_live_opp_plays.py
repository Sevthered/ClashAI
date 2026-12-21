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


def test_tower_tracker_recovers_from_a_low_misread_and_a_wrong_rubble_call():
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    full = [None, 3052, 3052, None, 3052, 3052]
    tt.update(full, 0.0)
    tt.update([None, 3052, 3052, None, 3052, 257], 1.0)              # a misread: 2572 read as 257
    for t in (1.5, 2.0, 2.5, 3.0, 3.5):                              # then unread: the rubble rule fires
        frac, alive = tt.update([None] * 6, t)
    assert frac[5] == 0.0 and not alive[5]
    tt.update([None, 3052, 3052, None, 3052, 2572], 4.0)
    frac, alive = tt.update([None, 3052, 3052, None, 3052, 2572], 4.5)
    assert frac[5] == 0.0                                            # one higher read is not enough
    frac, alive = tt.update([None, 3052, 3052, None, 3052, 2572], 5.0)
    assert abs(frac[5] - 2572 / 3052) < 1e-6 and alive[5]            # held for 1 s: restored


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
