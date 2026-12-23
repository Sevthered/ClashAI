"""LivePolicy.decide: a Log waiting for its cast time against a Goblin Barrel is not the model's to spend (owner 2026-12-23)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
from pipeline import obs_contract as OC  # noqa: E402
from pipeline.live.agent import COSTS, XBOW30_BAB, LivePolicy  # noqa: E402
from pipeline.live.barrel import BarrelThreat  # noqa: E402
from pipeline.live.guards import SiegeWatch, WinconWatch  # noqa: E402
from pipeline.live.perception import Reads  # noqa: E402


def _pol(monkeypatch):
    pol = LivePolicy.__new__(LivePolicy)
    pol.slot_of_bab = {k: i for i, k in enumerate(XBOW30_BAB)}
    pol.costs = [float(COSTS[k]) for k in XBOW30_BAB]
    pol.done, pol.prev_hand, pol.last_elixir = [], None, None
    pol.siege, pol.wincon = SiegeWatch(), WinconWatch()
    pol.threat_guard = pol.wincon_guard = pol.siege_reserve = pol.log_guard = False
    pol.reserve, pol.tau, pol.device, pol.grid, pol.slot_card, pol.slot_form = 0.0, 0.5, "cpu", "floor", None, None
    pol.board = lambda r, *a: SimpleNamespace(t_sec=r.t_sec)
    monkeypatch.setattr(OC, "to_tokens", lambda bs, n: (None, None, None))
    pol.policy = SimpleNamespace(row=lambda *a: {}, forward_batch=lambda rows, dev: (None, None, [0.9], np.ones((1, 8), bool)))

    def live_decide(policy, enc, heads, p, allowed, **k):            # a model that loves the Log, then the cheapest card
        order = [XBOW30_BAB.index("the_log")] + list(np.argsort(pol.costs))
        s = next((int(i) for i in order if allowed[i]), None)
        return {"play": s is not None, "slot": s, "cell": 600, "why": "gate" if s is not None else "no_affordable"}
    pol.E = SimpleNamespace(MAX_U=64, live_decide=live_decide,
                            allowed_slots=lambda hand, costs, el: hand & (np.array(costs) <= el))
    return pol


def _decide(pol, t, barrel):
    r = Reads(True, "x", 1.0, t, 5, ["the_log", "knight", "tesla", "x_bow"], [True] * 4, None, [None] * 6)
    pol.prev_hand = list(r.hand)
    return pol.decide(r, [1.0] * 6, [True] * 6, barrel=barrel)


def test_the_log_is_held_until_its_cast_time_then_cast(monkeypatch):
    pol = _pol(monkeypatch)
    assert _decide(pol, 50.0, None)["card"] == "the_log"
    th = BarrelThreat("L", 3.5, 50.0, cast_at=50.4)
    d = _decide(pol, 50.0, th)
    assert d["card"] == "knight" and d["log_held"] and "rule" not in d      # other cards stay the model's choice
    d = _decide(pol, 50.5, th)
    assert d["card"] == "the_log" and d["rule"] == "barrel" and "log_held" not in d
    assert _decide(pol, 53.0, None)["card"] == "the_log"
