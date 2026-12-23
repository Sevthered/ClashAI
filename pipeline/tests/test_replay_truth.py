"""pipeline.replay_truth: a simulated board that the real match rules out ends the usable part of a replay."""
import numpy as np

from pipeline.replay_truth import Truth, impossible, rows_down

FULL = 3052


def _rec(frames, final, *, seconds=170.0, crowns=(0, 0), sim_final=None, log=(), data_i=None, king=(4824, 4824)):
    """``frames``: {tick: ((blue L, R), (red L, R))} princess HP; ``final``: the same pair at the real end."""
    def towers(hp):
        out = []
        for s in (0, 1):
            out.append([s, "king", None, 9000, 3000, 4824, 4824])
            out += [[s, "princess", ln, x, 6500, h, FULL] for ln, x, h in (("L", 3500, hp[s][0]), ("R", 14500, hp[s][1])) if h]
        return out
    side = lambda hp, k: {"king": k, "princess0": hp[0], "princess1": hp[1], "total": 0}
    sim = sim_final or final
    return {"frames": [{"tick": t, "towers": towers(hp)} for t, hp in frames.items()], "play_frames": [], "log": list(log),
            "expected": {"crowns_by_side": {"0": crowns[0], "1": crowns[1]}, "seconds": seconds, "data_i": data_i,
                         "tower_hp_by_side": {str(s): side(final[s], king[s]) for s in (0, 1)}},
            "resim": {"crowns_by_side": {"0": crowns[0], "1": crowns[1]},
                      "tower_hp_by_side": {str(s): side(sim[s], 4824) for s in (0, 1)}}}


UP = ((FULL, FULL), (FULL, FULL))
none_down = np.zeros((1, 2, 2), bool)


def _down(side, lane):
    d = none_down.copy()
    d[0, side, lane] = True
    return d


def test_a_tower_down_that_never_fell_cuts_the_replay_there():
    t = Truth(_rec({0: UP, 1000: UP, 1020: ((FULL, FULL), (0, FULL))}, UP))
    assert t.first_false == 1020
    assert t.keep([1000], none_down).all() and not t.keep([1040], none_down).any()


def test_overtime_means_both_sides_were_level():
    """One tower fell on red in the end, in overtime: at 2:30 it cannot be down yet."""
    end = ((FULL, FULL), (0, FULL))
    t = Truth(_rec({0: UP, 3000: end}, end, seconds=230.0, crowns=(1, 0)))
    assert t.first_false == 3000
    both = ((0, FULL), (0, FULL))
    t = Truth(_rec({0: UP, 3000: both, 3700: both}, ((0, FULL), (0, 0)), seconds=230.0, crowns=(2, 1), sim_final=UP))
    assert t.first_false == np.inf
    d = _down(0, 0) | _down(1, 0)
    assert t.keep([3700], d).all() and not t.keep([3000], d).any()      # exact in overtime; unproven before it
    t = Truth(_rec({0: UP, 3700: UP}, ((0, FULL), (0, 0)), seconds=230.0, crowns=(2, 1)))
    assert t.first_false == 3700                                         # still standing at 3:05: false too


def test_tower_hp_below_the_real_end_is_false_by_lane_when_known():
    end = ((2000, 1000), (FULL, FULL))
    sim = {0: UP, 500: ((1500, 2500), (FULL, FULL))}
    assert Truth(_rec(sim, end)).first_false == np.inf                   # sorted: 1500 >= 1000, 2500 >= 2000
    assert Truth(_rec(sim, end, data_i=0)).first_false == 500            # left ended at 2000, it cannot be at 1500
    assert Truth(_rec(sim, end, data_i=1)).first_false == np.inf         # left is princess1 = 1000


def test_a_pocket_troop_proves_the_fall():
    end = ((FULL, FULL), (0, FULL))
    play = dict(side=0, tick=900, card="knight", x=3500, y=20000, accepted=True)
    rec = _rec({0: UP, 880: UP, 920: UP}, end, crowns=(1, 0), log=[play], sim_final=UP)
    assert Truth(rec).first_false == 920                                  # the tower still stands in the simulation
    rec = _rec({0: UP, 880: end, 920: end}, end, crowns=(1, 0), log=[play], sim_final=((0, 0), (0, 0)))
    t = Truth(rec)
    assert not t.right_end and t.keep([920], _down(1, 0)).all() and not t.keep([880], _down(1, 0)).any()
    miner = dict(play, card="miner")
    assert Truth(_rec({0: UP, 920: UP}, end, crowns=(1, 0), log=[miner])).first_false == np.inf


def test_no_real_hp_keeps_nothing():
    rec = _rec({0: UP}, UP)
    rec["expected"]["tower_hp_by_side"]["1"] = {}
    assert not Truth(rec).keep([0], none_down).any()


def test_rows_down_turns_the_board_round_for_side_1():
    sc = np.ones((2, 70), np.float32)
    sc[:, 65] = 0                                                          # MY left princess down, for each player
    d = rows_down(sc, [0, 1])
    assert d[0].tolist() == [[True, False], [False, False]] and d[1].tolist() == [[False, False], [False, True]]
    bad = impossible(sc, [0, 1], [100, 100], np.array([[1, 0], [1, 0]]), np.array([0, 0]), np.array([False, False]))
    assert bad.tolist() == [False, True]
