"""pipeline/live/agent.py state trackers (TowerTracker, MatchClock, snap_tap): no BuildABot data needed, so these
run everywhere (they used to sit in test_live_opp_plays.py, which skips without the data)."""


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


def test_tower_tracker_ignores_a_dropped_digit_that_alternates():
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 3052, 3052, None, 3052, 2761], 0.0)
    t = 1.0
    for v in [276, 2726, 276, 2726, None, 276, 2726]:                 # match 6: "2726" read as "276" every other frame
        frac, _ = tt.update([None, 3052, 3052, None, 3052, v], t)
        t += 0.5
    assert abs(frac[5] - 2726 / 3052) < 1e-6                         # max = the side's princess max; never took 276
    for v in [1500, 1490]:                                            # a real big drop: two readings agree
        frac, _ = tt.update([None, 3052, 3052, None, 3052, v], t)
        t += 0.5
    assert abs(frac[5] - 1490 / 3052) < 1e-6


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


def test_tower_tracker_first_misread_does_not_freeze_a_princess():
    """Review 2026-12-21: a first read of 352 (true 3052) became the max; true reads above it were refused, so the
    tower showed 100% and never fell for the whole match."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 3052, 3052, None, 352, 3052], 0.0)
    for k in range(1, 10):
        frac, alive = tt.update([None, 3052, 3052, None, 3052, 3052], k * 0.5)
    assert abs(frac[4] - 1.0) < 1e-6
    for k in range(10, 14):
        frac, alive = tt.update([None, 3052, 3052, None, 1500, 3052], k * 0.5)
    assert abs(frac[4] - 1500 / 3052) < 1e-6 and alive[4]


def test_tower_tracker_first_read_after_damage_uses_the_sibling_max():
    """A princess first read already damaged (digits hidden early in match 11) reads as a fraction of its sibling."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    frac, _ = tt.update([None, 2534, 2534, None, 3052, None], 0.0)
    frac, _ = tt.update([None, 2534, 2534, None, 3052, 2000], 0.5)
    assert abs(frac[5] - 2000 / 3052) < 1e-6


def test_tower_tracker_a_lone_damaged_first_read_recovers_its_max():
    """No sibling read yet: a higher read that holds for recover_s raises the max (and the current value)."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 2534, 2534, None, None, 1200], 0.0)
    for k in range(1, 5):
        frac, _ = tt.update([None, 2534, 2534, None, None, 3052], k * 0.5)
    assert abs(frac[5] - 1.0) < 1e-6
    tt.update([None, 2534, 2534, None, None, 1526], 3.0)
    frac, _ = tt.update([None, 2534, 2534, None, None, 1526], 3.5)   # a big drop needs a second reading
    assert abs(frac[5] - 0.5) < 1e-6


def test_tower_tracker_king_max_follows_princesses_read_later():
    """No princess read on the first update: the king used to keep the level-11 fallback (4824) all match."""
    from pipeline.live.agent import TowerTracker, KING_PER_PRINCESS
    tt = TowerTracker()
    tt.update([None] * 6, 0.0)
    tt.update([None, 2534, 2534, None, 3052, 3052], 0.5)
    frac, _ = tt.update([2000, 2534, 2534, None, 3052, 3052], 1.0)
    assert abs(frac[0] - 2000 / (2534 * KING_PER_PRINCESS)) < 1e-6


def test_match_clock_ignores_a_one_read_jump_and_takes_a_confirmed_one():
    """Review 2026-12-21: an overtime '+1:40' read as '1:40' moved the clock from 200 to 80."""
    from pipeline.live.agent import MatchClock
    c = MatchClock()
    c(200.0, 0.0)
    assert c(201.0, 1.0) == 200.0
    assert c(81.0, 1.5) >= 200.0                                     # one misread: held
    assert c(202.0, 2.0) >= 201.0                                    # the real timer carries on
    for k, t in enumerate((10.0, 10.5, 11.0)):                       # three reads running agree: a real jump
        v = c(t, 3.0 + 0.5 * k)
    assert v <= 11.0


def test_a_princess_unread_after_a_fast_fall_is_rubble():
    """auto23 match 3: my princess read 1775 (70%), then fell in one burst and was never read again."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 2534, 2534, None, 3052, 3052], 0.0)
    tt.update([None, 2534, 1775, None, 3052, 3052], 0.5)
    for k in range(2, 36):
        frac, alive = tt.update([None, 2534, None, None, 3052, 3052], k * 0.5)
        if k * 0.5 < 15.0:
            assert alive[2]
    assert frac[2] == 0.0 and not alive[2]


def test_a_full_princess_unread_for_a_long_stretch_stands():
    """auto23: a full enemy princess (2786) went unread for 9.6 s and 9.9 s while standing."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 2534, 2534, None, 2786, 2786], 0.0)
    for k in range(1, 30):
        frac, alive = tt.update([None, 2534, 2534, None, None, 2786], k * 0.5)
    assert alive[4] and frac[4] == 1.0


def test_one_high_misread_does_not_become_the_side_max():
    """Review 2026-12-21: a first read of 5052 (true 3052) spread to both princesses and never came down."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 2534, 2534, None, 5052, 3052], 0.0)
    for k in range(1, 6):
        frac, _ = tt.update([None, 2534, 2534, None, 3052, 3052], k * 0.5)
    assert abs(frac[4] - 1.0) < 1e-6 and abs(frac[5] - 1.0) < 1e-6


def test_a_slightly_high_misread_held_does_not_raise_the_max():
    """auto24: 3092 for 3052 held a second and became the max."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 2534, 2534, None, 3052, 3052], 0.0)
    tt.update([None, 2534, 2534, None, 3052, 3052], 0.5)
    for k in range(2, 8):
        tt.update([None, 2534, 2534, None, 3092, 3052], k * 0.5)
    frac, _ = tt.update([None, 2534, 2534, None, 1526, 3052], 4.5)
    frac, _ = tt.update([None, 2534, 2534, None, 1526, 3052], 5.0)
    assert abs(frac[4] - 0.5) < 1e-6


def test_a_first_read_dropped_digit_against_the_sibling_is_refused():
    """Review 2026-12-21: with the sibling's max known, a first read 352 (3052) was taken as 11.5% and then rubble."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 2534, 2534, None, None, 3052], 0.0)
    tt.update([None, 2534, 2534, None, None, 3052], 0.5)
    for k in range(2, 10):
        frac, alive = tt.update([None, 2534, 2534, None, 352, 3052], k * 0.5)
    assert alive[4] and frac[4] is None or frac[4] == 1.0


def test_dropped_leading_digit_with_a_zero():
    from pipeline.live.agent import TowerTracker as T
    assert T.dropped_digit(52, 1052) and T.dropped_digit(52, 3052)
    assert not T.dropped_digit(52, 1152) and not T.dropped_digit(5, 1052)


def test_my_king_max_when_known():
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker(my_king_max=4824.0)
    tt.update([None, 2534, 2534, None, 3052, 3052], 0.0)
    frac, _ = tt.update([2412, 2534, 2534, None, 3052, 3052], 0.5)
    assert abs(frac[0] - 0.5) < 1e-6


def test_refused_dropped_digit_reads_are_not_rubble():
    """auto23 match 3: an enemy princess at 2184 read '284' for 8 s running; refused reads counted as unread and the
    long-unread rule called it destroyed."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 3052, 3052, None, 3052, 2184], 0.0)
    for k in range(1, 20):
        frac, alive = tt.update([None, 3052, 3052, None, 3052, 284], k * 0.5)
    assert alive[5] and abs(frac[5] - 2184 / 3052) < 1e-6


def test_tesla_is_tapped_right_of_its_corner():
    """auto23-27: the tap on the corner itself landed one tile left (x >= 7)."""
    from pipeline.live.agent import snap_tap, tap_point
    x, y = snap_tap("tesla", 9.1 / 18, 20.9 / 32)
    tx, ty = tap_point("tesla", x, y)
    assert (round(x * 18, 6), round(y * 32, 6)) == (9.0, 21.0) and (round(tx * 18, 6), round(ty * 32, 6)) == (9.5, 21.0)
    assert tap_point("x_bow", 0.5, 0.6) == (0.5, 0.6)


def test_damage_and_a_lost_digit_on_the_same_read():
    """auto26 match 8: 1511 read 151 for 19 s; auto24 match 9: 1110 read 110 for 60 s."""
    from pipeline.live.agent import TowerTracker
    for before, read, after in ((1630, 151, 1290), (1200, 110, 988), (2500, 282, 1865)):
        tt = TowerTracker()
        tt.update([None, 2534, 2534, None, 3052, 3052], 0.0)
        t = 0.0
        for v in [2600, before, before] + [read] * 20:
            t += 0.5
            frac, alive = tt.update([None, 2534, 2534, None, v, 3052], t)
        assert alive[4] and abs(frac[4] - before / 3052) < 1e-6, read
        for v in (after, after):
            t += 0.5
            frac, _ = tt.update([None, 2534, 2534, None, v, 3052], t)
        assert abs(frac[4] - after / 3052) < 1e-6


def test_a_princess_burst_down_a_digit_place_is_taken():
    """auto23 match 5: 2286 -> 882 -> 640 -> rubble was real."""
    from pipeline.live.agent import TowerTracker
    tt = TowerTracker()
    tt.update([None, 2534, 2286, None, 3052, 3052], 0.0)
    for k, v in enumerate((882, 640, 519), 1):
        frac, _ = tt.update([None, 2534, v, None, 3052, 3052], k * 0.5)
    assert abs(frac[2] - 519 / 2534) < 1e-6


def test_a_king_losing_any_digit_is_a_misread():
    from pipeline.live.agent import TowerTracker as T
    assert T.lost_digit(415, 4300, True) and T.lost_digit(343, 3500, True) and T.lost_digit(681, 2700, True)
    assert not T.lost_digit(681, 2700, False) and not T.lost_digit(980, 1100, True) and not T.lost_digit(95, 199, True)


def test_a_king_that_fell_far_while_unread_is_taken():
    """Review 2026-12-24: 2100, unread, then 950 was refused for the rest of the match (1950 without its 1)."""
    from pipeline.live.agent import TowerTracker
    def king(gap_s):
        tt = TowerTracker(my_king_max=4824)
        tt.update([None, 2534, 2534, None, 3052, 3052], -1.0)          # a king shows no number until it is hit
        for k in range(4): tt.update([2100, 2534, 2534, None, 3052, 3052], k * .5)
        t = 1.5
        while t < 1.5 + gap_s: t += .5; tt.update([None, 2534, 2534, None, 3052, 3052], t)
        for _ in range(6): t += .5; frac, _ = tt.update([950, 2534, 2534, None, 3052, 3052], t)
        return round(frac[0] * 4824)
    assert king(8) == 950
    assert king(1) == 2100                                    # no gap: still the usual lost digit
