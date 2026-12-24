"""pipeline.live.defence: when it looks, what it asks, when it overrules, and that nothing it does can stop the model from playing."""
import json
import sys
import time
from types import SimpleNamespace as N

import pytest

from pipeline.live import defence as D

U = lambda bab, side, col, row, held=False: N(bab=bab, side=side, x=col / 18, y=1 - row / 32, held=held)
HOG = [U("hog_rider", 1, 3.5, 17.6)]
FULL, UP = (1.0,) * 6, (True,) * 6
KNIGHT = dict(play=True, card="knight", x=3.5 / 18, y=1 - 13.5 / 32, rule="wincon")
OPTS = [dict(card="knight", x=3.5, y=13.5, cost=3), dict(card="tesla", x=8.0, y=11.0, cost=4), dict(card="archers", x=6.5, y=8.5, cost=3), dict(card="x_bow", x=9.5, y=9.5, cost=6)]


def check(loss, mode="on", delay=0.0, asked=None, clock=None):
    """``loss``: our card -> damage."""
    def ask(fights, timeout):
        if asked is not None: asked.append(fights)
        if delay > timeout: return None
        inv = {v: k for k, v in D.SIM_CARD.items()}
        return [loss[inv[f["plays"][0][0]]] for f in fights]
    c = D.DefenceCheck(ask, mode=mode, **({"clock": clock} if clock else {})); c.new_match()
    return c


def seen(c, units=HOG, t=10.0, frac=FULL, alive=UP):
    c.watch(t, units, frac, alive); return c


LOSS = dict(knight=951, tesla=0, archers=634, x_bow=0)


def test_a_clearly_better_choice_of_the_model_replaces_its_play():
    asked = []; c = seen(check(LOSS, asked=asked))
    opt, rec = c.review(10.0, KNIGHT, lambda: OPTS)
    assert opt["card"] == "tesla" and rec["acted"] and rec["model"][-1] == 951                       # X-Bow is as good and dearer
    f = asked[0][0]
    assert f["enemy"] == "HogRider" and f["at"] == [3.5, 17.5] and f["enemy_level"] == 11 and f["plays"] == [["Knight", 3.5, 13.5, 36]]
    assert len(asked[0]) == 4 and {p["plays"][0][3] for p in asked[1]} == {31, 41}                   # its own play is asked once; the finals again early and late


def test_a_dearer_card_must_save_more():
    go = lambda k, x: seen(check(dict(knight=k, tesla=2000, archers=2000, x_bow=x))).review(10.0, KNIGHT, lambda: OPTS)[0]
    assert go(590, 0) is None and go(610, 0)["card"] == "x_bow"                                      # 300 + 3 elixir x 100
    cheap = seen(check(dict(LOSS, tesla=250, archers=200))).review(10.0, KNIGHT, lambda: OPTS)[0]
    assert cheap["card"] == "archers"                                                                # X-Bow 0 + 300, Tesla 250 + 100, Archers 200


def test_a_small_gain_leaves_the_model_alone():
    opt, rec = seen(check(dict(LOSS, knight=317, tesla=100, x_bow=100))).review(10.0, KNIGHT, lambda: OPTS)
    assert opt is None and not rec.get("would_swap") and "failed" not in rec


@pytest.mark.parametrize("mode,match,acts", [("off", 1, False), ("shadow", 1, False), ("on", 2, True), ("alternate", 1, True), ("alternate", 2, False)])
def test_modes(mode, match, acts):
    c = check(LOSS, mode=mode); c.match = match
    opt, rec = seen(c).review(10.0, KNIGHT, lambda: OPTS)
    assert (opt is not None) == acts == rec["acted"] and rec["would_swap"]


def test_an_attacker_the_simulator_is_not_proven_on_is_only_logged():
    opt, rec = seen(check(LOSS), [U("prince", 1, 3.5, 17.6)]).review(10.0, KNIGHT, lambda: OPTS)
    assert opt is None and rec["would_swap"] and not rec["acted"] and not rec["tested"]


def test_when_it_does_not_look():
    none = (None, None)
    assert check(LOSS).review(10.0, KNIGHT, lambda: OPTS) == none                                    # nothing seen
    assert seen(check(LOSS), HOG + [U("witch", 1, 9, 25)]).review(10.0, KNIGHT, lambda: OPTS) == none  # not alone
    assert seen(check(LOSS), [U("hog_rider", 1, 3.5, 12.0)]).review(10.0, KNIGHT, lambda: OPTS) == none  # first seen past the river
    assert seen(check(LOSS)).review(10.0, dict(KNIGHT, play=False), lambda: OPTS) == none            # the model waits
    assert seen(check(LOSS)).review(10.0, dict(KNIGHT, rule="barrel"), lambda: OPTS) == none
    assert seen(check(LOSS)).review(12.5, KNIGHT, lambda: OPTS) == none                              # too late: the board has moved on
    c = seen(check(LOSS)); c.watch(10.5, HOG + [U("bat", 1, 9, 20)], FULL, UP); assert c.review(10.5, KNIGHT, lambda: OPTS) == none      # company arrived
    c = check(LOSS); c.watch(9.8, [U("witch", 1, 9, 25)], FULL, UP); assert seen(c).review(10.0, KNIGHT, lambda: OPTS) == none      # one read ago she was there
    assert seen(check(LOSS), HOG + [U("witch", 1, 9, 25, held=True)]).review(10.0, KNIGHT, lambda: OPTS) == none                     # carried through a lost read
    c = seen(check(LOSS)); c.played(); assert c.review(10.5, KNIGHT, lambda: OPTS) == none           # already answered
    c = seen(check(LOSS)); c.new_match(); assert c.review(10.5, KNIGHT, lambda: OPTS) == none


def test_a_hog_seen_again_is_the_same_attack():
    c = seen(check(LOSS)); c.watch(10.5, [], FULL, UP); c.watch(11.0, HOG, FULL, UP)                 # one lost read
    assert c.attack.t0 == 10.0
    c.watch(20.0, HOG, FULL, UP); assert c.attack.t0 == 20.0


def test_the_fight_carries_the_real_towers_and_our_bodies():
    asked = []; c = check(LOSS, asked=asked); c.tower_level = 9
    seen(c, HOG + [U("archer", 0, 5.0, 16.4), U("tower", 0, 1, 1)], frac=(None, .5, 0.0, 1, 1, 1), alive=(True, True, False, True, False, True))
    c.review(10.5, KNIGHT, lambda: OPTS); f = asked[0][0]
    assert f["tower_hp"] == [4824, 1267, 0] and f["own"] == [["Archer", 5.0, 17.6]] and f["plays"][0][3] == 46      # not in the river; 0.5 s later
    assert f["foe_towers"] == [1, 0, 1] and f["strict"] and f["fall"] == D.FALL


def test_no_answer_in_time_or_a_failed_fight_leaves_the_model_alone():
    opt, rec = seen(check(LOSS, delay=9)).review(10.0, KNIGHT, lambda: OPTS); assert opt is None and "failed" in rec
    c = seen(D.DefenceCheck(lambda f, t: [None] * len(f), mode="on")); opt, rec = c.review(10.0, KNIGHT, lambda: OPTS); assert opt is None and "failed" in rec


def test_the_budget_is_shared_by_both_rounds():
    now = [0.0]; left = []
    def ask(f, timeout): left.append(timeout); now[0] += 0.3; return [951] + [0] * (len(f) - 1)
    c = seen(D.DefenceCheck(ask, mode="on", clock=lambda: now[0])); c.review(10.0, KNIGHT, lambda: OPTS)
    assert left == pytest.approx([D.BUDGET_S, D.BUDGET_S - 0.3])


FAKE = "import sys,json,time\nprint(json.dumps({'ready':1}),flush=True)\nfor l in sys.stdin:\n q=json.loads(l); m=q['fights'][0]\n if m=='die': sys.exit(1)\n time.sleep(m); print(json.dumps({'id':q['id'],'damage':[q['id']]}),flush=True)\n"


def test_the_pool_survives_slow_and_dead_simulators():
    p = D.SimPool(argv=[sys.executable, "-c", FAKE]); assert p.start(10)
    assert p.ask([0], 2) == [1]
    t = time.monotonic(); assert p.ask([0.6], 0.1) is None and time.monotonic() - t < 0.3
    assert p.ask([0], 3) is None; time.sleep(0.6); assert p.ask([0], 3) == [3]                       # one question at a time; never the late answer to question 2
    t = time.monotonic(); assert p.ask([1.5], 0.1) is None
    for _ in range(200): assert p.ask([0], 0.01) is None                                             # nothing more goes into the pipe while one is open
    assert time.monotonic() - t < 1.0
    time.sleep(1.7); assert p.ask([0], 2) == [5]
    assert p.ask(["die"], 2) is None and p.ask([0], 1) is None and p.error
    p.close()
    q = D.SimPool(argv=["/no/such/python"]); assert not q.start(1) and q.ask([0], 1) is None
    q = D.SimPool(argv=[sys.executable, "-c", "import time; time.sleep(9)"]); assert not q.start(0.5); assert q.proc.poll() is not None


def test_a_stuck_simulator_is_ended(monkeypatch):
    monkeypatch.setattr(D, "HUNG_S", 0.2)
    p = D.SimPool(argv=[sys.executable, "-c", FAKE]); assert p.start(10) and p.ask([60], 0.05) is None
    time.sleep(0.3); assert p.ask([0], 1) is None and "stuck" in p.error and p.proc.wait(3) is not None


@pytest.fixture(scope="module")
def sim():
    if not D.SIM_PYTHON.exists(): pytest.skip("no simulator on this machine")
    p = D.SimPool(1); assert p.start(60), p.error
    yield lambda **k: p.ask([{**dict(enemy="HogRider", at=[3.5, 17.5], enemy_level=11, levels=D.LEVELS, tower_level=9, tower_hp=[4824, 2534, 2534], own=[], plays=[]), **k}], 30)[0]
    p.close()


def test_the_real_simulator(sim):
    assert sim() == 2534 and sim(plays=[["Tesla", 8, 11, 36]]) == 0
    assert sim(tower_hp=[4824, 250, 2534]) == 250 and sim(tower_hp=[4824, 250, 2534], fall=1500) == 1750      # a tower about to fall is worth more than its last HP
    assert sim(at=[14.5, 17.5], tower_hp=[4824, 250, 2534], fall=1500) == 2534 + 1500                         # the other lane: that tower
    assert sim(enemy="Nope") is None and sim(enemy="Knight", at=[9.5, 16.0]) is None


def test_the_pocket_opens_only_with_their_tower_down(sim):
    pocket = dict(plays=[["Knight", 3.5, 20.5, 36]], strict=True)
    assert sim(**pocket) is None and sim(**pocket, foe_towers=[1, 1, 0]) is None                              # it would land on our side instead
    assert sim(**pocket, foe_towers=[1, 0, 1]) is not None
    right = dict(plays=[["Knight", 14.5, 20.5, 36]], strict=True)
    assert sim(**right, foe_towers=[1, 1, 0]) is not None and sim(**right, foe_towers=[1, 0, 1]) is None


def test_levels_from_the_battle_log(tmp_path):
    f = tmp_path / "b.jsonl"; card = lambda n, l, m: dict(name=n, level=l, maxLevel=m)
    row = lambda t, l: json.dumps(dict(type="PvP", battleTime=t, team=[dict(cards=[card("Fireball", l, 14), card("Knight", 12, 16)], supportCards=[card("Tower Princess", 10, 16)])]))
    f.write_text(row("20261224T2", 10) + "\n" + row("20261224T1", 8) + "\n")
    lv, tower = D.read_levels(f); assert (lv["Fireball"], lv["Tesla"], tower) == (12, D.LEVELS["Tesla"], 10)
    assert D.read_levels(tmp_path / "none") == (D.LEVELS, 9)


def test_in_the_real_loop(monkeypatch, tmp_path):
    """run_live end to end on the scripted phone of test_live_loop: the swapped card is the one tapped, logged and booked; a simulator that does not start changes nothing."""
    import pipeline.live.agent as A
    import pipeline.live.perception as P
    from pipeline.tests import test_live_loop as L
    hog = lambda t: [N(bab="hog_rider", side=1, x=3.5 / 18, y=1 - 17.6 / 32, held=False)] if 20 <= t < 22 else []
    real_read = P.Reads
    monkeypatch.setattr(P, "Reads", lambda *a: real_read(*a[:9], units=hog(a[3] or 0)))
    monkeypatch.setattr(A, "_jsonable", lambda r: {"t_sec": r.t_sec})
    started = []

    class Pool:
        def __init__(self, n, log=None): self.ok = started.append(n) or len(started) == 1; self.error = None if self.ok else "test"

        def start(self): return self.ok

        def ask(self, fights, timeout): return [900 if f["plays"][0][0] == "Knight" else 0 for f in fights]

        def close(self): started.append("closed")
    monkeypatch.setattr(D, "SimPool", Pool)
    main, make = A.main, {}

    def with_options(argv):                                                                          # the fake policy of test_live_loop, plus the two new methods
        pol = A.LivePolicy
        pol.options = lambda self, r: [dict(card="tesla", slot=1, cell=7, x=8.0, y=11.0, cost=4)]
        pol.swap = lambda self, d, r, o: dict(d, card=o["card"], hand_pos=1, tap=[.1, .2], swapped_from=[d["card"]])
        return main(argv)
    monkeypatch.setattr(A, "main", with_options)
    for n, acted in ((1, True), (2, False)):
        d = tmp_path / str(n); d.mkdir()
        _, ev, taps, _ = L.play(monkeypatch, d, lambda t: ("battle", t), 40.0, "--defence-check", "on", wants=lambda t: 20.4 < t < 21.2)
        plays = [e for e in ev if e.get("decision", {}).get("play")]
        assert plays and [t for t, k in taps if k == "card"]
        assert (plays[0]["decision"]["card"], bool(plays[0].get("defence", {}).get("acted"))) == (("tesla", True) if acted else ("knight", False))
        assert all("defence" not in e for e in plays[1:])                                            # one look an attack
    assert "closed" in started


def test_a_check_that_can_only_log_taps_first_and_a_dead_simulator_is_reported(monkeypatch, tmp_path):
    import pipeline.live.agent as A
    import pipeline.live.perception as P
    from pipeline.tests import test_live_loop as L
    real_read, order = P.Reads, []
    monkeypatch.setattr(P, "Reads", lambda *a: real_read(*a[:9], units=[N(bab="hog_rider", side=1, x=3.5 / 18, y=1 - 17.6 / 32, held=False)] if 20 <= (a[3] or 0) % 40 < 22 else []))
    monkeypatch.setattr(A, "_jsonable", lambda r: {"t_sec": r.t_sec})

    class Pool:
        error = None

        def __init__(self, n, log=None): pass

        def start(self): return True

        def ask(self, fights, timeout):
            order.append("sim"); Pool.error = "died" if len(order) > 4 else None
            return [900 if f["plays"][0][0] == "Knight" else 0 for f in fights]

        def close(self): pass
    monkeypatch.setattr(D, "SimPool", Pool)
    main = A.main

    def go(argv):
        A.LivePolicy.options = lambda self, r: [dict(card="tesla", slot=1, cell=7, x=8.0, y=11.0, cost=4)]
        import pipeline.live.control as K
        real_play = K.Controller.play
        K.Controller.play = lambda self, *a: (order.append("tap"), real_play(self, *a))[1]
        return main(argv)
    monkeypatch.setattr(A, "main", go)
    _, ev, _, _ = L.play(monkeypatch, tmp_path, lambda t: ("battle", t), 75.0, "--defence-check", "shadow", wants=lambda t: 20.4 < t < 20.9 or 60.4 < t < 60.9)
    assert order[:3] == ["tap", "sim", "sim"]
    plays = [e for e in ev if e.get("decision", {}).get("play")]
    assert plays[0]["defence"]["would_swap"] and not plays[0]["defence"]["acted"] and plays[0]["decision"]["card"] == "knight"
    off = [e for e in ev if e.get("event") == "defence_off"]; assert len(off) == 1 and off[0]["error"] == "died"


# ---------------------------------------------------------------- full boards
CROWD = [U("witch", 1, 4.0, 16.0), U("barbarian", 1, 5.0, 12.0), U("bat", 1, 9.0, 24.0, held=True), U("archer", 0, 6.0, 9.0)]


def board(loss, mode="on", asked=None, **k):
    """``loss``: our card -> (what we lose, what they lose)."""
    def ask(fights, timeout):
        if asked is not None: asked.append(fights)
        inv = {v: k for k, v in D.SIM_CARD.items()}
        return [list(loss[inv[f["plays"][0][0]]]) for f in fights]
    c = D.DefenceCheck(ask, mode=mode, scope="board", **k); c.new_match(); return c


BL = dict(knight=(1500, 0), tesla=(600, 0), archers=(700, 0), x_bow=(0, 0))


def test_a_crowded_board_is_put_down_as_read():
    asked = []; c = seen(board(BL, asked=asked), CROWD, frac=(1, .5, 1, 1, 1, 1), alive=(True, True, True, True, False, True)); assert c.may_act
    opt, rec = c.review(10.0, KNIGHT, lambda: OPTS); f = asked[0][0]
    assert f["enemy"] is None and f["foes"] == [["Witch", 4.0, 16.0, D.FOE_HP], ["Barbarian", 5.0, 12.0, D.FOE_HP], ["Bat", 9.0, 24.0, D.FOE_HP]]      # the one carried through a lost read too
    assert f["own"] == [["Archer", 6.0, 9.0]] and f["tower_hp"] == [4824, 1267, 2534] and f["foe_towers"] == [1, 0, 1] and f["until"] == 200 and f["both"]
    assert f["plays"] == [["Knight", 3.5, 13.5, 6]] and {p["plays"][0][3] for p in asked[1]} == {1, 11}
    assert opt["card"] == "archers" and rec["acted"] and rec["attack"] == "board"                    # X-Bow saves 1500 for 3 elixir more (900), Tesla 900 for 1 (300): both less than 800 for none


def test_damage_we_deal_counts_half():
    go = lambda deal: seen(board(dict(BL, knight=(1500, deal), tesla=(3000, 0), x_bow=(3000, 0))), CROWD).review(10.0, KNIGHT, lambda: OPTS)[0]
    assert go(900)["card"] == "archers" and go(1100) is None                                         # 800 less taken against 450 / 550 less dealt


def test_when_the_board_is_not_looked_at():
    none = (None, None)
    for units in ([], [U("witch", 1, 4, 24)], [U("bomb", 1, 4, 10)], [U("archer", 0, 4, 10)]): assert seen(board(BL), units).review(10.0, KNIGHT, lambda: OPTS) == none and not seen(board(BL), units).may_act
    c = seen(board(BL), CROWD)
    assert c.review(10.0, dict(KNIGHT, card="x_bow"), lambda: OPTS) == none and c.review(10.0, dict(KNIGHT, play=False), lambda: OPTS) == none and c.review(10.0, dict(KNIGHT, rule="barrel"), lambda: OPTS) == none
    weak = [N(bab="witch", side=1, x=.2, y=.6, held=False, score=.3)]; assert seen(board(BL), weak).review(10.0, KNIGHT, lambda: OPTS) == none
    assert not seen(board(BL, mode="shadow"), CROWD).may_act                                         # the caller taps first


def test_a_lone_hog_keeps_its_own_check_and_later_plays_get_the_board():
    asked = []; c = board(BL, asked=asked); c.ask = lambda f, t: (asked.append(f), [951 if x["plays"][0][0] == "Knight" else 0 for x in f] if f[0]["enemy"] else [[0, 0]] * len(f))[1]
    seen(c); c.review(10.0, KNIGHT, lambda: OPTS); assert asked[0][0]["enemy"] == "HogRider"
    c.played(); asked.clear(); c.watch(10.5, HOG, FULL, UP); c.review(10.5, KNIGHT, lambda: OPTS); assert asked[0][0]["enemy"] is None
    asked.clear(); seen(c, [U("prince", 1, 3.5, 17.6)], t=30.0); c.review(30.0, KNIGHT, lambda: OPTS); assert asked[0][0]["enemy"] is None      # not a tested lone attacker: the board


def test_the_coin():
    for v, acts in ((.2, True), (.8, False)):
        opt, rec = seen(board(BL, mode="coin", toss=lambda: v), CROWD).review(10.0, KNIGHT, lambda: OPTS)
        assert (opt is not None) == acts == rec["acted"] == rec["coin"] and rec["would_swap"]
    _, rec = seen(board(dict(BL, knight=(0, 0)), mode="coin"), CROWD).review(10.0, KNIGHT, lambda: OPTS); assert "coin" not in rec          # no swap, no toss
    _, rec = seen(check(LOSS, mode="coin"), [U("prince", 1, 3.5, 17.6)]).review(10.0, KNIGHT, lambda: OPTS); assert rec["would_swap"] and "coin" not in rec      # could not act: no toss


def test_every_body_the_reader_can_say_is_known_to_the_simulator(sim):
    from pipeline.live.perception import detector_units
    assert set(detector_units()) - set(D.FOE_BODY) == D.NO_BODY - (D.NO_BODY - set(detector_units()))
    n = lambda *bodies: sim(enemy=None, at=None, enemy_level=10, foes=[[b, 3.5, 12.0, .7] for b in bodies], until=20, placed=True)
    assert n("Nope") == 0 and n("Knight", "Nope", "Witch") == 2
    assert not [b for b in sorted(set(D.FOE_BODY.values())) if n(b) != 1]


def test_every_play_is_judged_over_the_same_time(sim):
    """Review 2026-12-25: a board fight stopped at the first fallen tower, or when the last enemy died, so losing a tower early or leaving an enemy alive looked cheap."""
    pekkas = [["Pekka", 14.0, 11.0, 1], ["Pekka", 15.0, 11.0, 1]]; f = dict(enemy=None, at=None, enemy_level=10, until=200, both=True, tower_hp=[4824, 60, 2534], fall=500)
    assert sim(**f, foes=pekkas + [["Goblin_Stab", 3.5, 9.0, 1]])[0] >= sim(**f, foes=pekkas)[0] > 1000
    ours = dict(f, own=[["Knight", 3.5, 24.0]]); assert sim(**ours, foes=[["Skeleton", 14.0, 9.0, 1]])[1] == sim(**ours, foes=[["Skeleton", 14.0, 9.0, 1], ["Golem", 9.0, 30.0, 1]])[1] > 0


def test_an_enemy_without_a_body_means_no_verdict():
    opt, rec = seen(board(BL), CROWD + [U("new_card", 1, 4, 12)]).review(10.0, KNIGHT, lambda: OPTS); assert opt is None and rec["would_swap"] and rec["unknown"] == ["new_card"]
    assert seen(board(BL), CROWD + [U("bomb", 1, 4, 12)]).review(10.0, KNIGHT, lambda: OPTS)[0] is not None


def test_a_swap_keeps_a_guard_answered_only_if_it_still_is():
    from pipeline.live.agent import LivePolicy
    from pipeline.live import guards as G
    pol = LivePolicy.__new__(LivePolicy); hits = []; reads = N(hand=["knight", "tesla", "archers", "skeletons"])
    def run(opt, **still):
        hits.clear(); fs = []
        for k, v in still.items():
            def f(k=k): hits.append(k)
            f.still = v; fs.append(f)
        pol._pending = fs + [lambda: hits.append("old slot")]; pol._slot_played = lambda pos, c: hits.append((pos, c))
        pol.swap(dict(play=True, card="knight", x=.2, y=.6), reads, dict(dict(slot=1, cell=1, x=3.5, y=9.0), **opt))
        for f in pol._pending: f()
        return hits
    air = lambda c, x, y: c in ("tesla", "archers")
    assert run(dict(card="skeletons"), wincon=air) == [(3, "skeletons")] and run(dict(card="archers"), wincon=air) == ["wincon", (2, "archers")]
    seen_at = []; run(dict(card="tesla"), siege=lambda c, x, y: seen_at.append((c, x, y))); assert seen_at == [("tesla", 3.5, 23.0)]          # tiles from the left / from the TOP, as the guards count


def test_a_real_crowd_and_what_stops_it(sim):
    crowd = dict(enemy=None, at=None, enemy_level=10, foes=[["Barbarian", 3.0 + k, 13.0, .7] for k in range(4)], until=200, both=True)
    alone, fireball = sim(**crowd), sim(**crowd, plays=[["Fireball", 4.5, 12.0, 6]])
    assert alone[0] > 500 and fireball[0] < alone[0] / 2
    assert sim(**crowd, foe_towers=[1, 1, 1], fall=500, tower_hp=[4824, 100, 2534])[0] >= 600        # the fall counts here too
