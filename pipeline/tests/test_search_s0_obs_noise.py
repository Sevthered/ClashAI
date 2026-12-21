"""search_s0 --obs-noise / --learner-delay-ticks / --learner-extrap-ticks reach the LEARNER's cfg only."""
import pytest

from pipeline import search_s0 as S


def test_learner_overrides_from_args():
    base = S.live_cfg(0.65, "floor")
    got = S.learner_reader_cfg({"obs_noise": "recall=0.6,hp", "learner_delay_ticks": 30,
                                "learner_extrap_ticks": 10}, base)
    assert got["obs_noise"] == "recall=0.6,hp"
    assert got["action_delay_ticks"] == 30 and got["extrapolate_ticks"] == 10
    assert base["action_delay_ticks"] == 26 and "obs_noise" not in base      # the shared default is not mutated


def test_no_flags_is_unchanged():
    base = S.live_cfg(0.65, "floor")
    assert S.learner_reader_cfg({}, base) == base


def test_bad_spec_fails_early():
    with pytest.raises(ValueError):
        S.learner_reader_cfg({"obs_noise": "recall=2"}, S.live_cfg(0.65, "floor"))
