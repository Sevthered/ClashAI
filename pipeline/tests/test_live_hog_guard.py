"""The Hog Rider part of the win-condition guard (owner, 2026-12-24): one lost read does not restart it, and its Tesla goes on one exact corner."""
from types import SimpleNamespace as N

import pytest

from pipeline.live import guards as G

u = lambda bab, x, y, side=1: N(bab=bab, side=side, x=x / 18, y=y / 32, held=False)


def fires(reads):
    w = G.WinconWatch()
    return [w.update(t, us) is not None for t, us in reads]


def test_one_lost_read_does_not_restart_the_confirmation():
    assert fires([(0, [u("hog_rider", 3, 14.4)]), (.5, []), (1.0, [u("hog_rider", 3, 15.2)])]) == [False, False, True]
    assert fires([(0, [u("hog_rider", 3, 14.4)]), (.5, []), (1.0, []), (1.5, [u("hog_rider", 3, 15.2)])])[-1] is False      # too long ago
    assert fires([(0, [u("hog_rider", 3, 14.4)])]) == [False]                                                              # still two sightings
    assert not any(fires([(0, [u("giant", 3, 14.4)]), (.5, []), (1.0, [u("giant", 3, 15.2)])]))                              # Hog Rider only


def test_the_newest_sighting_decides_the_direction():
    assert fires([(0, [u("hog_rider", 3, 15.5)]), (.5, [u("hog_rider", 3, 14.4)]), (1.0, [u("hog_rider", 3, 14.6)])])[-1]      # one noisy old read
    assert not fires([(0, [u("hog_rider", 3, 15.5)]), (.5, [u("hog_rider", 3, 14.4)])])[-1]                                # moving away


def test_the_corner():
    th = lambda n, x: G.WinconThreat(n, x, 15, False)
    assert G.hog_tesla_spot(th("hog_rider", 3), []) == (8, 21) and G.hog_tesla_spot(th("hog_rider", 15), []) == (10, 21)
    assert G.hog_tesla_spot(th("royal_hog", 3), []) is None and G.hog_tesla_spot(th("hog", 3), []) is None          # "hog" is Mother Witch's
    assert G.hog_tesla_spot(th("hog_rider", 3), [u("x_bow", 8.5, 19.5, side=0)]) is None                                    # my X-Bow stands there
    assert G.hog_tesla_spot(th("hog_rider", 3), [u("x_bow", 14, 19.5, side=0)]) is not None
