"""Goblin Barrel in flight -> where it lands -> the answer (research/2026-12-21-barrel-miner/PLAN.md, S3).

``BarrelWatch.update(t, frame)`` runs ``flight_det`` (barrel_v1) on the frame. Two detections within ``PAIR_S`` moving
down the screen confirm a barrel; the princess tower on its side is the target (barrels are aimed at towers: every
auto18 / auto20 landing was beside a princess tower). The answer is cast at once: tap-to-live is 1.2-1.9 s (matches 14-15)
and a barrel is visible ~2-2.6 s before its goblins are read, so a cast now goes live as they land. The Log goes
LOG_BEHIND tiles behind the tower's front (it rolls toward the enemy, through the goblins); an Electro Spirit
goes in front of the tower.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "models" / "flight" / "barrel_v4" / "model.pt"
THR = 0.5
KING_PX = np.array([359.0, 234.0])
# my princess towers: (name, frame px centre, tile x) -- mi9se_720x1280 through the device warp (a Log behind the King
# tower does not fit the board, and King-tower barrels are rare)
MY_TOWERS = (("L", np.array([179.0, 825.0]), 3.5), ("R", np.array([538.0, 825.0]), 14.5))
# auto20: the barrel first RISES above the king on screen (y 180-212 < 234) and its screen path curves, so a straight
# king -> barrel line misses the tower by ~250 px. Confirm instead on two detections moving DOWN the screen
# (>= MIN_DROP_PX within PAIR_S, mostly vertical, the later one past MIN_Y), and take the tower on that side.
PAIR_S, MIN_DROP_PX, MIN_Y, MAX_DX_PER_DY = 1.2, 20.0, 300.0, 1.5
# Fixed false peaks (auto20 / auto19: on the enemy princess towers, scores 0.3-0.8): a detection with STATIC_N earlier
# detections within STATIC_R px in the last STATIC_S is scenery, never half of a pair (a barrel crosses ~100 px a read)
STATIC_R, STATIC_S, STATIC_N = 25.0, 3.0, 2
# Skeleton Barrel (a flying unit the reader names): it drops its skeletons at the tower it reaches. Cast the answer
# when it is SKEL_Y0..SKEL_Y1 tiles from the top in a princess lane (~1.5 s from the tower at 1.5 tiles/s), so the Log
# goes live as they fall.
SKEL_Y0, SKEL_Y1, SKEL_LANE_DX = 20.5, 23.5, 3.5
LOG_Y, SPIRIT_Y = 28.5, 23.5            # tiles from the top: behind the princess tower / in front of it
# Timing (2026-12-21, auto18-23 labels + 13 live barrel Logs of auto24/25): from the first sighting NEAR THE KING (frame
# y <= LAUNCH_Y_MAX) to the first goblin read is 3.09 s (p10 2.93, p90 3.18, 31 flights), so ~2.84 s to touchdown;
# a Log tapped at t crosses the tower's back edge at ~t + 2.3 s. Confirmation alone fires 1.2-4.2 s before landing,
# and auto25 m7 t158 cast at confirmation, ~0.4 s before the throw: the Log rolled past the tower before the third
# goblin landed. So the Log is cast LOG_AFTER_LAUNCH_S after the launch sighting (late is safer: goblins stay at the
# tower; early ones land behind the Log). A confirmed barrel stays pending PENDING_S for that.
LAUNCH_Y_MAX, LOG_AFTER_LAUNCH_S, PENDING_S = 240.0, 0.4, 2.0
# Both detections of a confirming pair score at least PAIR_MIN_SCORE (2 Hz replays: true flights a18-a23, which
# barrel_v4 trained on, min pair score p10 0.66 / median 0.81; the 9 live false alarms of auto24/25 0.51-0.72, 8 of
# them under 0.65; 0.65 keeps 46/51 true and 1/9 false). The weaker peaks still feed the static and launch tests.
# ... but that also missed the one real auto25 barrel (scored 0.5-0.67 mid-flight): the agent sets min_pair to THR
# once the opponent's Goblin Barrel has been seen (agent.barrel_threat), PAIR_MIN_SCORE before.
PAIR_MIN_SCORE = 0.65
# Launch rule (``launch_rule``; the live default by owner decision, 2026-12-22): THR is enough only when a barrel was sighted leaving the enemy
# King tower (frame y <= LAUNCH_NEAR_Y, within LAUNCH_NEAR_DX px of the king) in the last LAUNCH_S; PAIR_MIN_SCORE
# otherwise, whatever the opponent has shown. auto24-27, 27 matches, confirmations checked by eye: 15 of 15 real barrels and
# 5 false alarms, against 13 and 10 (research/2026-12-22-barrel-launch-rule). LAUNCH_NEAR_Y 240 gives 14 and 5; 250 was
# picked on the one barrel that missed.
LAUNCH_NEAR_Y, LAUNCH_NEAR_DX, LAUNCH_S = 250.0, 120.0, 1.6
DONE_S = 4.0                             # one answer per barrel; a new barrel needs this long after


@dataclass
class BarrelThreat:
    tower: str
    x: float                             # tiles: the target tower's x
    t_seen: float
    cast_at: float = 0.0                 # earliest time to cast the Log (launch sighting + LOG_AFTER_LAUNCH_S)


@dataclass
class BarrelWatch:
    model_path: Path = MODEL
    dets: list = field(default_factory=list)      # (t, frame px np.array, score)
    seen: list = field(default_factory=list)      # (t, frame px) of every detection, for the static test
    answered_t: Optional[float] = None
    pending: Optional[BarrelThreat] = None        # confirmed, not answered yet
    min_pair: float = PAIR_MIN_SCORE              # both detections of a confirming pair score at least this
    launch_rule: bool = False
    _model: object = None

    def reset(self) -> None:
        self.dets, self.seen, self.answered_t, self.pending = [], [], None, None

    def _detect(self, frame: np.ndarray) -> list:
        import torch
        from pipeline.flight_det import make_model, peaks, to_input
        if self._model is None:
            m = make_model()
            m.load_state_dict(torch.load(self.model_path, map_location="cpu"))
            m.eval()
            self._model = m
        with torch.no_grad():
            hm = torch.sigmoid(self._model(torch.from_numpy(to_input(frame)[None])))[0, 0].numpy()
        return peaks(hm, THR)

    def update(self, t: float, frame: np.ndarray) -> Optional[BarrelThreat]:
        found = self._detect(frame) if frame is not None and frame.shape[:2] == (1280, 720) else []
        return self.update_dets(t, [(np.array([x, y]), s) for x, y, s in found])

    def update_dets(self, t: float, found: list) -> Optional[BarrelThreat]:
        """``found``: [(frame px np.array, score)] on this read -> a confirmed, unanswered barrel's target, or None."""
        need = self.min_pair                             # before self.dets is cut to PAIR_S: LAUNCH_S looks further back
        if self.launch_rule:
            near = any(q[1] <= LAUNCH_NEAR_Y and abs(q[0] - KING_PX[0]) <= LAUNCH_NEAR_DX and t - t1 <= LAUNCH_S
                       for t1, q, _ in self.dets)
            need = THR if near else PAIR_MIN_SCORE
        self.seen = [x for x in self.seen if t - x[0] <= STATIC_S]
        static = [p for p, _ in found
                  if sum(1 for t0, q in self.seen if t0 < t and np.linalg.norm(p - q) <= STATIC_R) >= STATIC_N]
        self.seen += [(t, p) for p, _ in found]
        found = [(p, s) for p, s in found if not any(np.linalg.norm(p - q) <= STATIC_R for q in static)]
        self.dets = [d for d in self.dets if t - d[0] <= PAIR_S
                     and not any(np.linalg.norm(d[1] - q) <= STATIC_R for q in static)]   # its first sightings too
        best = None
        for p, s in found:
            if p[1] < MIN_Y or s < need:
                continue
            for t0, q, s0 in self.dets:
                dy, dx = p[1] - q[1], abs(p[0] - q[0])
                if t0 >= t or s0 < need or dy < MIN_DROP_PX or dx > MAX_DX_PER_DY * dy + 40:
                    continue
                name, _, tx = MY_TOWERS[0] if p[0] < KING_PX[0] else MY_TOWERS[1]
                launch = [t1 for t1, q1, _ in self.dets if q1[1] <= LAUNCH_Y_MAX and t1 <= t0]
                best = BarrelThreat(name, tx, t, (max(launch) + LOG_AFTER_LAUNCH_S) if launch else t)
        for p, s in found:
            self.dets.append((t, p, s))
        if self.answered_t is not None and t - self.answered_t < DONE_S:
            return None
        if best is not None and (self.pending is None or t - self.pending.t_seen > PENDING_S):
            self.pending = best                      # the first confirmation keeps its launch time
        if self.pending is not None and t - self.pending.t_seen > PENDING_S:
            self.pending = None
        return self.pending

    def skeleton_barrel(self, t: float, units) -> Optional[BarrelThreat]:
        """A Skeleton Barrel (real read) SKEL_Y0..SKEL_Y1 tiles from the top within SKEL_LANE_DX of a princess lane."""
        if self.answered_t is not None and t - self.answered_t < DONE_S:
            return None
        for u in units:
            if u.side != 1 or u.bab != "skeleton_barrel" or getattr(u, "held", False):
                continue
            x, y = u.x * 18, u.y * 32
            if not SKEL_Y0 <= y <= SKEL_Y1:
                continue
            for name, _, tx in MY_TOWERS:
                if abs(x - tx) <= SKEL_LANE_DX:
                    return BarrelThreat(name, tx, t)
        return None

    def answered(self, t: float) -> None:
        self.answered_t = t
        self.dets, self.pending = [], None


def answer_spot(card: str, th: BarrelThreat) -> tuple[float, float]:
    """Tiles (x, y) to cast ``card`` (the_log | electro_spirit) against a barrel at ``th``'s tower."""
    return th.x, (LOG_Y if card == "the_log" else SPIRIT_Y)
