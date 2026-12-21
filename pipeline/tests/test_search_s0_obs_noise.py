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


# ---- the learner / opponent cfg pair as _init_worker builds it, and the per-match row fields ---------------------
import sys  # noqa: E402
import types  # noqa: E402
from types import SimpleNamespace  # noqa: E402


class _NoDeck(Exception):
    pass


@pytest.fixture
def no_sim(monkeypatch):
    """_init_worker / setup_job without the Royale runtime: a stub pipeline.royale_env, fake checkpoints, no census,
    and E.SelfPlayMatch replaced by a recorder of the (learner cfg, opponent cfg) pair Runner.setup hands it."""
    env_mod = types.ModuleType("pipeline.royale_env")
    env_mod.RoyaleSelfPlayEnv, env_mod.UnsupportedDeck = (lambda **kw: SimpleNamespace(**kw)), _NoDeck
    monkeypatch.setitem(sys.modules, "pipeline.royale_env", env_mod)
    import pipeline.rl_royale as R
    monkeypatch.setattr(R, "league_decks", lambda path: [])
    monkeypatch.setattr(S.E, "load_policy", lambda path, dev="cpu": (SimpleNamespace(gid={}), {"grid": "floor"}))
    pairs = []
    monkeypatch.setattr(S.E, "SelfPlayMatch", lambda env, spec, k, lcfg, ocfg, learner, opp: pairs.append((lcfg, ocfg))
                        or SimpleNamespace(spec=spec))
    yield pairs
    S._W.clear()


WORKER = {"gen": "A", "s1": "S", "opps": ["gen", "s1"], "threads": 1, "tail_cap": 600, "horizon": 4.0,
          "interval": 1.0, "topk": 2, "cells": 2, "search_min_p": 0.0, "device": "cpu"}


@pytest.mark.parametrize("extra", [{}, {"opp_tau": 0.4, "opp_decide_every": 20}, {"opp_policy": "sample", "opp_T": 1.0}])
def test_worker_learner_cfg_carries_the_noise_opponent_cfg_does_not(no_sim, extra):
    spec = "side=enemy,recall=0.75,coast=1,junk=0.2,junk_mode=near_enemy,hp"
    S._init_worker({**WORKER, **extra, "obs_noise": spec, "learner_delay_ticks": 30, "tau_plain": 0.5})
    run = S._W["runner"]
    for opp_id in ("gen", "s1"):
        run.setup(opp_id, 3, list(S.E.ICEBOW_ENGINE_DECK))
    assert len(no_sim) == 2
    for lcfg, ocfg in no_sim:
        assert lcfg["obs_noise"] == spec and lcfg["action_delay_ticks"] == 30 and lcfg["tau"] == 0.5
        assert "obs_noise" not in ocfg and ocfg["action_delay_ticks"] == 26
    assert all("obs_noise" not in oc for _, oc in run.opps.values())


def test_worker_without_the_flag_has_no_noise_anywhere(no_sim):
    S._init_worker(dict(WORKER))
    S._W["runner"].setup("s1", 0, list(S.E.ICEBOW_ENGINE_DECK))
    (lcfg, ocfg), = no_sim
    assert "obs_noise" not in lcfg and "obs_noise" not in ocfg


@pytest.mark.parametrize("spec", ["recall=0.75,coast=1", None])
def test_every_match_row_records_tau_and_the_spec(no_sim, spec):
    args = {**WORKER, "tau_plain": 0.5}
    if spec:
        args["obs_noise"] = spec
    S._init_worker(args)
    run = S._W["runner"]
    run.play = lambda arm, m, deadline=None: {"arm": arm, "outcome": "win"}
    run.last_result = {}
    rec = S._run_job(("plain", "s1", 0, 0.0))
    assert (rec["tau_plain"], rec["obs_noise"]) == (0.5, spec) and rec["outcome"] == "win"
    skipped = S._run_job(("plain", "s1", 1, 1.0))              # deadline long past: a skipped row, still tagged
    assert skipped["skipped"] == "wall budget" and (skipped["tau_plain"], skipped["obs_noise"]) == (0.5, spec)
