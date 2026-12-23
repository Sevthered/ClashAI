"""LivePolicy: my just-played card stays on the board until it is read (A1), its slot holds the next card (A2), and no
play is made while the elixir does not read (A6)."""
from types import SimpleNamespace

from pipeline.live.agent import OWN_SHOW_BUILDING_S, OWN_SHOW_S, XBOW30_BAB, LivePolicy
from pipeline.live.perception import Detection


def _pol(plays=()):
    pol = LivePolicy.__new__(LivePolicy)
    pol.slot_of_bab = {k: i for i, k in enumerate(XBOW30_BAB)}
    pol.done = [(int(t * 20), pol.slot_of_bab[c], x / 18, y / 32) for t, c, x, y in plays]
    return pol


def _shown(pol, t, units=()):
    r = SimpleNamespace(t_sec=t, units=list(units))
    pol.show_own(r)
    return [(d.bab, d.side, round(d.x * 18, 1), round(d.y * 32, 1), d.held) for d in r.units[len(units):]]


def test_a_played_card_is_shown_until_its_time_is_up():
    pol = _pol([(10.0, "knight", 3.5, 20.5)])
    assert _shown(pol, 11.0) == [("knight", 0, 3.5, 20.5, True)]
    assert _shown(pol, 10.0 + OWN_SHOW_S + 0.1) == []
    assert _shown(pol, 9.0) == []                            # a clock that went back
    pol = _pol([(10.0, "tesla", 9.0, 21.0)])
    assert _shown(pol, 10.0 + OWN_SHOW_BUILDING_S - 0.1)


def test_bodies_and_spells():
    assert len(_shown(_pol([(10.0, "skeletons", 9.5, 20.5)]), 11.0)) == 3
    assert [u[2] for u in _shown(_pol([(10.0, "archers", 9.5, 20.5)]), 11.0)] == [9.0, 10.0]
    assert _shown(_pol([(10.0, "fireball", 9.5, 6.5), (10.0, "the_log", 9.5, 20.5)]), 11.0) == []


def test_a_card_that_reads_is_not_added_twice():
    pol = _pol([(10.0, "knight", 3.5, 20.5)])
    mine = Detection("knight", 0, 3.6 / 18, 19.0 / 32, 0.8, "knight")
    theirs = Detection("knight", 1, 3.6 / 18, 19.0 / 32, 0.8, "knight")
    assert _shown(pol, 12.0, [mine]) == [] and len(_shown(pol, 12.0, [theirs])) == 1


def test_the_slot_just_played_holds_the_next_card():
    pol = _pol()
    pol.hand_mem, pol.next_mem = ["knight", "tesla", "archers", "x_bow"], "fireball"
    pol._slot_played(0, "knight")
    assert pol.hand_mem[0] == "fireball" and pol.next_mem is None       # the cycle is not known yet
    pol.hand_mem, pol.next_mem, pol.played = ["knight", "tesla", "archers", "x_bow"], "fireball", ["skeletons", "the_log",
                                                                                                   "electro_spirit"]
    pol._slot_played(3, "x_bow")
    assert pol.hand_mem[3] == "fireball" and pol.next_mem == "skeletons"
    pol._slot_played(0, "knight")                                        # a second play before the first slot filled
    assert pol.hand_mem[0] == "skeletons" and pol.next_mem == "the_log"
