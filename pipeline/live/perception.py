"""Screen readers for the live bridge: one 720x1280 frame -> units, hand, elixir, timer, tower HP.

The models are ClashRoyaleBuildABot's (Peter Batchelor, MIT; https://github.com/Pbatch/ClashRoyaleBuildABot,
weights https://huggingface.co/PBatch23888/clashroyale), run here as their FP32 ONNX files through onnxruntime.
The crop boxes and the decode steps below are ports of that project's ``constants/screenshot.py`` and
``detectors/{unit_detector,card_detector,digit_model,timer_reader,tower_hp_reader}.py`` (2026-12, v2.0.0).

Every model reads a 368x652 RGB "reference" frame: the phone runs at ``wm size 720x1280`` (16:9, the layout the
models were trained on) and each frame is shrunk to 368x652 with an area filter (Pillow BOX). Their frames were
an on-device downscale + JPEG q80; ours are a scrcpy H.264 decode, so check the reads on recorded frames
(``python -m pipeline.live.perception --frames DIR``) before trusting the thresholds.

Coordinates out of here are the obs contract's board frame: x across, y down the screen, me at the bottom, both
in [0, 1] of the 18 x 32-tile board (a unit's FOOT, as BuildABot's model gives it).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "models" / "buildabot"
SRC = MODELS / "src" / "clashroyalebuildabot"

REF_W, REF_H = 368, 652
ROWS, COLS = 32, 18

# --- boxes in the 368x652 reference frame (left, top, right, bottom): BuildABot constants/screenshot.py ---
NEXT_CARD_BOX = (27, 610, 55, 645)
HAND_BOXES = [(87 + 66 * i, 546, 148 + 66 * i, 622) for i in range(4)]
CARD_BOXES = [NEXT_CARD_BOX, *HAND_BOXES]
ELIXIR_NUMBER_BOX = (100, 618, 132, 646)
# BuildABot's box is (304, 31, 368, 68); on the Mi 9 SE at 720x1280 the timer model reads nothing there and reads
# every sampled frame (2:31 .. 0:05, +1:50) with the box 9 px higher (measured 2026-12-21 over offsets -20..0)
TIMER_BOX = (304, 22, 368, 59)
# vertical shifts (reference px) tried for a tower whose HP does not read at the box: arenas draw it at different heights
TOWER_DY = (0, -2, -4, -6, -8, -10, -12, -14, -16, -18, -20, 2, 4)   # 2-px steps: the enemy king's 4824 sits at -6;
# at -8 it reads "484" at conf 0.81-0.91 and the old 4-px search locked there (13 of 28 matches of auto23, 2026-12-21)
TOWER_KEEP_CONF = 0.95                      # a read at the remembered height below this re-searches every height
TOWER_BLANK_EVERY = 4                       # a BLANK read (unhit king, rubble) re-searches only every Nth call: it
# was the bulk of the cost (tower reads 37 -> 62 ms a frame on auto23 when every blank re-searched)
MIN_TOWER_HP = 20       # a shifted box could catch a level badge (9..15); no standing tower reads below this
UNIT_VIEW_BOX = (8, 33, 360, 513)
# TOWER order of the obs contract: my K, my L, my R, opp K, opp L, opp R
TOWER_BOXES = [(147, 488, 221, 520), (65, 400, 129, 432), (245, 400, 309, 432),
               (147, 37, 221, 69), (65, 104, 129, 136), (245, 104, 309, 136)]
# tower tiles (x0, y0, x1, y1), inclusive, counted from the BOTTOM-left: BuildABot constants/device_screen.py
TOWER_TILES = [(7, 1, 10, 4), (2, 5, 4, 7), (13, 5, 15, 7), (7, 27, 10, 30), (2, 24, 4, 26), (13, 24, 15, 26)]
RIVER_ROWS = (15, 16)                       # bottom-origin rows of the river
BRIDGE_COLS = frozenset({2, 3, 4, 13, 14, 15})
JUMPS_RIVER = frozenset({"dark_prince", "hog", "hog_rider", "prince", "ram_rider", "royal_hog"})
CAN_LAND_ON_TOWERS = frozenset({"bomb", "phoenix_egg"})

OFFSET_CONF = 0.4                           # unit_detector: cells at or above this move to their foot
# Barrel goblins standing at my princess towers mostly score under OFFSET_CONF (tower art and level tags cover them):
# enemy goblin cells within GOBLIN_NEAR_R tiles of either tower's centre pass at GOBLIN_NEAR_CONF instead, and enemy
# goblins are not blocked on my princess tiles (their feet often read inside the footprint). Frames with a goblin read,
# goblins standing there: 20% before, 29% with the threshold alone, 54% with both; false goblins on 5 of 1589
# other reads, never two running (auto23-25 frames 2026-12-22, research/2026-12-22-goblin-mask).
GOBLIN_NEAR_CONF, GOBLIN_NEAR_R = 0.2, 3.0
MY_PRINCESS_XY = ((3.5, 25.5), (14.5, 25.5))   # tiles from the top-left: centres of TOWER_TILES[1] and [2]
# The archer drawn on a standing enemy princess tower reads as a unit on many tower skins (princess, skeleton, wizard,
# little_prince ...), its foot just behind the footprint: a ghost enemy for most of a match. No unit is taken with its
# foot in this box (|x - tower| < GHOST_DX tiles, y in GHOST_Y from the top) while that tower stands. Against the enemy
# level badges of auto24/25: about 550 ghosts and no real enemy inside (2026-12-22, research/2026-12-22-tower-ghost).
GHOST_DX, GHOST_Y, ENEMY_PRINCESS_X = 0.9, (4.0, 5.05), (3.5, 14.5)
MERGE_RADIUS = 0.6                          # tiles: greedy NMS on feet
DUP_R = 0.6                                 # tiles: a same-name mine/enemy pair this close is one body
RENAME_FLOOR = 0.05
DIGIT_MIN_CONF = 0.8
TIMER_IN_BATTLE_CONF = 0.95                 # state_reader: "in battle" = timer read this surely
MEMORY_BONUS = 0.1                          # card_detector: last frame's card keeps its place
GREY_STD = 5.0
OVERTIME_LEN_S = 120.0                      # the overtime clock counts down from 2:00 (assumed; check on a frame)

# BuildABot unit name -> our vocab key, where the two differ (pipeline.vocab); None = no class of ours
UNIT_ALIASES = {
    "barbarian": "barbarians", "bat": "bats", "brawler": None, "elite_barbarian": "elite_barbarians",
    "elixir_golem_large": "elixir_golem", "elixir_golem_medium": "elixir_golemite",
    "elixir_golem_small": "elixir_golemite", "goblin": "goblins", "guard": "guards", "hog": "mother_witch_hog",
    "minion": "minions", "phoenix_egg": "phoenix", "rascal_boy": "rascals", "rascal_girl": "rascals",
    "royal_guardian": None, "royal_hog": "royal_hogs", "skeleton": "skeletons", "skeleton_dragon": "skeleton_dragons",
    "spear_goblin": "spear_goblins", "wall_breaker": "wall_breakers", "zappy": "zappies",
    "goblinstein_doctor": "goblinstein", "spirit_empress_mounted": "spirit_empress_air", "bomb": None,
}


def detector_units() -> list[str]:
    """``DETECTOR_UNITS`` of BuildABot's unit_detector.py, lower-case: the channel order (unit i = channels 2i
    ours, 2i + 1 the enemy's)."""
    src = (SRC / "detectors" / "unit_detector.py").read_text(encoding="utf-8")
    body = re.search(r"DETECTOR_UNITS = \[(.*?)\]", src, re.S).group(1)
    return [n.lower() for n in re.findall(r"Units\.([A-Z_]+)", body)]


def game_data() -> dict:
    return json.loads((SRC / "data" / "game_data.json").read_text(encoding="utf-8"))


def to_ref(img: np.ndarray) -> np.ndarray:
    """An RGB frame of any size -> the 368x652 reference frame (area-filtered)."""
    from PIL import Image
    if img.shape[:2] == (REF_H, REF_W):
        return img
    return np.asarray(Image.fromarray(img).resize((REF_W, REF_H), Image.Resampling.BOX))


def crop(img: np.ndarray, box: Sequence[int]) -> np.ndarray:
    l, t, r, b = box
    return img[t:b, l:r]


def ctc_decode(probs: np.ndarray, chars: str) -> tuple[str, float]:
    """BuildABot digit_model.decode: greedy CTC; a digit's confidence = its surest column, the reading's = its
    least sure digit (1.0 for no digit)."""
    best = probs.argmax(-1)
    text, prev, conf, run = "", 0, 1.0, 0.0
    for c, p in zip(best, probs.max(-1)):
        if c != prev:
            if prev:
                conf = min(conf, run)
            run = 0.0
            if c:
                text += chars[c - 1]
        if c:
            run = max(run, float(p))
        prev = c
    if prev:
        conf = min(conf, run)
    return text, conf


@dataclass
class Detection:
    """A unit on the board: our vocab key (None if we have no class for it), side 0 = mine / 1 = enemy, foot in
    the board frame, the model's score, and BuildABot's own unit name."""
    key: Optional[str]
    side: int
    x: float
    y: float
    score: float
    bab: str
    held: bool = False                        # not read this time: carried from an earlier read (LivePolicy.coast)
    hits: int = 1                             # reads running this detection was seen on (LivePolicy.coast)
    y0: Optional[float] = None                # measured y (tiles from the top) before LivePolicy.lead moved it
    vy: Optional[float] = None                # measured y velocity (tiles/s, + = toward me); None = not measured
    vx: Optional[float] = None                # measured x velocity (tiles/s); None = not measured
    scores: Optional[np.ndarray] = field(default=None, compare=False, repr=False)   # enemy only: every unit's score here


@dataclass
class Reads:
    in_battle: bool
    timer_text: Optional[str]
    timer_conf: float
    t_sec: Optional[float]                    # seconds since the start (180 - time left; overtime past 180)
    elixir: Optional[int]
    hand: list[Optional[str]]                 # 4 deck card names (BuildABot snake keys) or None (empty / unread)
    ready: list[bool]                         # card drawn in colour (affordable)
    next_card: Optional[str]
    tower_hp: list[Optional[int]]             # 6, TOWER order; None = not read
    units: list[Detection] = field(default_factory=list)


class Perception:
    """All five readers. ``deck``: BuildABot card keys of my 8 cards (``x_bow``, ``the_log``, ...)."""

    def __init__(self, deck: Sequence[str], models: Path = MODELS, threads: int = 2):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        load = (lambda n: ort.InferenceSession(str(models / f"{n}.onnx"), opts, providers=["CPUExecutionProvider"]))
        self.units_m, self.card_m = load("units_tiles"), load("card_embedder")
        self.elixir_m, self.timer_m, self.hp_m = load("elixir_digits"), load("timer_digits"), load("tower_hp_digits")
        gd = game_data()
        self.deck = list(deck)
        unknown = [c for c in self.deck if c not in gd["cards"]]
        if unknown:
            raise KeyError(f"cards not in BuildABot's game_data: {unknown}")
        # card embeddings: arts <card> and <card>_ev1 of my deck, plus the empty slot ("blank")
        z = np.load(models / "card_embeddings.npz")
        names, vecs = [str(n) for n in z["names"]], z["vectors"].astype(np.float32)
        arts, owners = [], []
        for j, c in enumerate(self.deck):
            for a in (c, f"{c}_ev1"):
                if a in names:
                    arts.append(vecs[names.index(a)])
                    owners.append(j)
        if sorted(set(owners)) != list(range(len(self.deck))):
            raise KeyError(f"no card art for {[c for j, c in enumerate(self.deck) if j not in owners]}")
        arts.append(vecs[names.index("blank")])
        self.art_vectors, self.art_owners = np.stack(arts), owners
        self._last_cards: Optional[list] = None
        # units: channel names, which of mine my deck can make, what towers / the river block
        self.units = detector_units()
        n_ch = self.units_m.get_outputs()[0].shape[1]
        self.units = self.units[: n_ch // 2]
        mine = {u for c in self.deck for u in gd["cards"][c].get("units") or []}
        self.deck_units = np.array([i for i, u in enumerate(self.units) if u in mine], np.int64)
        info = gd["units"]
        blocked_t = [u not in CAN_LAND_ON_TOWERS and (not info[u]["flying"] or info[u]["building"])
                     for u in self.units]
        blocked_r = [b and u not in JUMPS_RIVER for b, u in zip(blocked_t, self.units)]
        self._blocked_t = np.repeat(blocked_t, 2)
        self._blocked_r = np.repeat(blocked_r, 2)
        groups = []
        for i, u in enumerate(self.units):
            for s in (0, 1):
                if blocked_t[i]:
                    groups.append(s)
                elif info[u]["flying"]:
                    groups.append(2 + s)
                else:
                    groups.append(4 + 2 * i + s)
        self._groups = np.array(groups, np.int64)
        from pipeline import vocab
        self.key_of = {}
        for u in self.units:
            if u in UNIT_ALIASES:
                self.key_of[u] = UNIT_ALIASES[u]
                continue
            gn = info[u].get("game_name") or ""
            k = next((c for c in (vocab.engine_key(gn) if gn else None, u) if c and c in vocab._ID), None)
            self.key_of[u] = k

    # ---------------------------------------------------------------- digits
    def _digits(self, sess, crops: list[np.ndarray], chars: str) -> list[tuple[str, float]]:
        _, h, w, _ = sess.get_inputs()[0].shape
        batch = np.zeros((len(crops), h, w, 3), np.uint8)
        for im, c in zip(batch, crops):
            ch, cw = min(c.shape[0], h), min(c.shape[1], w)
            im[:ch, :cw] = c[:ch, :cw]
        probs = sess.run(None, {sess.get_inputs()[0].name: batch})[0]
        return [ctc_decode(p, chars) for p in probs]

    def read_timer(self, ref: np.ndarray) -> tuple[Optional[str], float, Optional[float]]:
        (text, conf), = self._digits(self.timer_m, [crop(ref, TIMER_BOX)], "0123456789:+")
        m = re.fullmatch(r"(\+?)(\d):([0-5]\d)", text or "")
        if not m:
            return (text or None), conf, None
        left = int(m.group(2)) * 60 + int(m.group(3))
        t = 180.0 + (OVERTIME_LEN_S - left) if m.group(1) else 180.0 - left
        return text, conf, t

    def read_elixir(self, ref: np.ndarray) -> Optional[int]:
        (text, conf), = self._digits(self.elixir_m, [crop(ref, ELIXIR_NUMBER_BOX)], "0123456789")
        if text and conf >= DIGIT_MIN_CONF and int(text) <= 10:
            return int(text)
        return None

    def read_towers(self, ref: np.ndarray) -> list[Optional[int]]:
        """Each tower's HP. The HP sits higher in some arenas (BuildABot: "the bars sit a little higher in some arenas";
        match 11 of 2026-12-21: the enemy princesses' digits were drawn just above the box, so every read came back
        empty and the policy saw full towers all match). A tower is read at its last good height first; when that
        is not a confident read, every height in TOWER_DY is tried and the most confident read wins and is kept."""
        dys = getattr(self, "_tower_dy", None)
        if dys is None:
            dys = self._tower_dy = [0] * len(TOWER_BOXES)
            self._tower_calls = 0
        self._tower_calls += 1
        out = []
        boxes = [(l, t + dy, r, b + dy) for (l, t, r, b), dy in zip(TOWER_BOXES, dys)]
        first = self._digits(self.hp_m, [crop(ref, bx) for bx in boxes], "0123456789")
        ok = lambda tx, c: bool(tx) and c >= DIGIT_MIN_CONF and int(tx) >= MIN_TOWER_HP
        out: list = [None] * len(TOWER_BOXES)
        retry, crops, owners = [], [], []                   # every tower's other heights in ONE model run (cost)
        for i, (text, conf) in enumerate(first):
            if text and conf >= TOWER_KEEP_CONF and int(text) >= MIN_TOWER_HP:
                out[i] = int(text)
                continue
            if not text and self._tower_calls % TOWER_BLANK_EVERY != 1:
                continue                                    # blank: searched again on a later call
            retry.append(i)
            l, t, r, b = TOWER_BOXES[i]
            for dy in TOWER_DY:
                if dy != dys[i]:
                    crops.append(crop(ref, (l, max(0, t + dy), r, b + dy)))
                    owners.append((i, dy))
        res = self._digits(self.hp_m, crops, "0123456789") if crops else []
        for i in retry:
            cands = [(c, tx, dy) for (tx, c), (j, dy) in zip(res, owners) if j == i and ok(tx, c)]
            text, conf = first[i]
            if ok(text, conf):
                cands.append((conf, text, dys[i]))          # the remembered height competes too
            if not cands:
                continue
            best = max(cands, key=lambda x: x[0])
            # a read that is another candidate with one digit missing (4824 -> 484) loses to it unless clearly surer
            longer = [c for c in cands if len(c[1]) == len(best[1]) + 1
                      and any(c[1][:k] + c[1][k + 1:] == best[1] for k in range(len(c[1])))]
            if longer:
                alt = max(longer, key=lambda x: x[0])
                if alt[0] >= best[0] - 0.05:
                    best = alt
            self._tower_dy[i] = best[2]
            out[i] = int(best[1])
        return out

    def reset_towers(self) -> None:
        """Forget the per-tower read heights (a new match may be in another arena)."""
        self._tower_dy = None

    # ---------------------------------------------------------------- cards
    def read_cards(self, ref: np.ndarray) -> tuple[list[Optional[str]], list[bool], Optional[str]]:
        from PIL import Image
        from scipy.optimize import linear_sum_assignment
        crops = [crop(ref, b) for b in CARD_BOXES]
        batch = np.stack([np.asarray(Image.fromarray(c).resize((56, 72), Image.Resampling.BOX
                                                                if c.shape[1] >= 56 else Image.Resampling.BICUBIC))
                          for c in crops])
        emb = self.card_m.run(None, {self.card_m.get_inputs()[0].name: batch})[0]
        art = 1.0 - emb @ self.art_vectors.T
        n = len(self.deck)
        costs = np.full((len(crops), n + len(crops)), np.inf)
        for a, owner in enumerate(self.art_owners):
            costs[:, owner] = np.minimum(costs[:, owner], art[:, a])
        costs[:, n:] = art[:, -1:]
        if self._last_cards is not None:
            for p in range(1, 5):
                kept = {self._last_cards[p], self._last_cards[0]} - {None}
                for j, c in enumerate(self.deck):
                    if c in kept:
                        costs[p, j] -= MEMORY_BONUS
        _, idx = linear_sum_assignment(costs)
        cards = [self.deck[i] if i < n else None for i in idx]
        self._last_cards = cards

        def coloured(c: np.ndarray) -> bool:
            h, w = c.shape[:2]
            a = c[int(0.1 * h):int(0.7 * h), int(0.2 * w):int(0.8 * w)].astype(np.float32)
            return bool(np.mean(np.std(a, axis=2)) > GREY_STD)
        ready = [cards[i + 1] is not None and coloured(crops[i + 1]) for i in range(4)]
        return cards[1:], ready, cards[0]

    # ---------------------------------------------------------------- units
    def _blocked(self, standing: Sequence[bool]) -> np.ndarray:
        """[C, 32, 18] (top-origin rows): tiles a channel's unit cannot stand on."""
        C = len(self._blocked_t)
        m = np.zeros((C, ROWS, COLS), bool)
        for (x0, y0, x1, y1), up in zip(TOWER_TILES, standing):
            if up:
                m[self._blocked_t, ROWS - 1 - y1:ROWS - y0, x0:x1 + 1] = True
        if "goblin" in self.units:                       # barrel goblins at my princess towers: see GOBLIN_NEAR_CONF
            for x0, y0, x1, y1 in TOWER_TILES[1:3]:
                m[2 * self.units.index("goblin") + 1, ROWS - 1 - y1:ROWS - y0, x0:x1 + 1] = False
        water = np.zeros((ROWS, COLS), bool)
        for y in RIVER_ROWS:
            water[ROWS - 1 - y] = [x not in BRIDGE_COLS for x in range(COLS)]
        m |= self._blocked_r[:, None, None] & water
        return m

    def _min_conf(self, probs: np.ndarray, sub: int) -> np.ndarray:
        """[C, rows, cols]: the score each cell needs (OFFSET_CONF; enemy goblins at my princess towers less)."""
        need = np.full(probs.shape, OFFSET_CONF, np.float32)
        if "goblin" in self.units:
            r, c = np.indices(probs.shape[1:])
            near = np.any([np.hypot((c + 0.5) / sub - x, (r + 0.5) / sub - y) <= GOBLIN_NEAR_R
                           for x, y in MY_PRINCESS_XY], axis=0)
            need[2 * self.units.index("goblin") + 1][near] = GOBLIN_NEAR_CONF
        return need

    @staticmethod
    def _tower_ghost(x: float, y: float, standing: Sequence[bool]) -> bool:
        """Is a foot at tile (x, y) from the top-left the archer of a standing enemy princess tower? (GHOST_DX)"""
        return GHOST_Y[0] <= y < GHOST_Y[1] and any(up and abs(x - tx) < GHOST_DX
                                                    for tx, up in zip(ENEMY_PRINCESS_X, standing[4:6]))

    def read_units(self, ref: np.ndarray, standing: Sequence[bool] = (True,) * 6) -> list[Detection]:
        view = np.ascontiguousarray(crop(ref, UNIT_VIEW_BOX)[None])
        probs, offsets = self.units_m.run(None, {self.units_m.get_inputs()[0].name: view})
        probs, offsets = probs[0], offsets[0]
        sub = probs.shape[1] // ROWS
        blocked = self._blocked(standing)
        bsub = blocked.repeat(sub, 1).repeat(sub, 2)
        probs = np.where(bsub, 0, probs).astype(np.float32)
        # name allies from my deck's units only (BuildABot name_allies, others weight 0)
        if self.deck_units.size:
            side = probs[0::2]
            fav = self.deck_units
            best = fav[np.argmax(side[fav], axis=0)]
            named = np.zeros_like(side)
            named[fav] = side[fav]
            r, c = np.indices(best.shape)
            bs = side[best, r, c]
            named[best, r, c] = np.where(bs >= RENAME_FLOOR, np.maximum(bs, side.max(axis=0)), bs)
            probs[0::2] = named
        ch, rows, cols = np.nonzero(probs >= self._min_conf(probs, sub))
        scores = probs[ch, rows, cols]
        groups = self._groups[ch]
        feet = (np.stack([rows, cols], 1) + offsets[:, rows, cols].T.astype(np.float64)) / sub
        out: list[Detection] = []
        kept: list[np.ndarray] = []
        cur = -1
        for k in np.lexsort((-scores, groups)):
            g = int(groups[k])
            if g != cur:
                cur, kept = g, []
            foot = feet[k]
            tr = int(np.clip(np.floor(foot[0]), 0, ROWS - 1))
            tc = int(np.clip(np.floor(foot[1]), 0, COLS - 1))
            if blocked[int(ch[k]), tr, tc] or self._tower_ghost(float(foot[1]), float(foot[0]), standing):
                continue
            if any(np.hypot(*(foot - o)) < MERGE_RADIUS for o in kept):
                continue
            kept.append(foot)
            u = self.units[int(ch[k]) // 2]
            r, c = int(rows[k]), int(cols[k])            # every name's best score around the cell, for names.EnemyNamer
            sc = probs[1::2, max(0, r - 1):r + 2, max(0, c - 1):c + 2].max((1, 2)) if int(ch[k]) % 2 else None
            out.append(Detection(self.key_of.get(u), int(ch[k]) % 2,
                                 float(np.clip(foot[1] / COLS, 0, 1)), float(np.clip(foot[0] / ROWS, 0, 1)),
                                 float(scores[k]), u, scores=sc))
        # one body, both channels (match 12: each of my Archers also read as an enemy Archer on the same tile): drop
        # the weaker of a same-name pair closer than DUP_R tiles on opposite sides
        drop = set()
        for i, a in enumerate(out):
            for j, b in enumerate(out):
                if i < j and a.bab == b.bab and a.side != b.side and \
                        np.hypot((a.x - b.x) * COLS, (a.y - b.y) * ROWS) < DUP_R:
                    drop.add(j if a.score >= b.score else i)
        return [d for k, d in enumerate(out) if k not in drop]

    # ---------------------------------------------------------------- all
    def read(self, img: np.ndarray, standing: Sequence[bool] = (True,) * 6, units: bool = True) -> Reads:
        ref = to_ref(img)
        text, conf, t = self.read_timer(ref)
        el = self.read_elixir(ref)
        in_battle = t is not None and conf >= TIMER_IN_BATTLE_CONF
        hand, ready, nxt = self.read_cards(ref) if in_battle else ([None] * 4, [False] * 4, None)
        hp = self.read_towers(ref) if in_battle else [None] * 6
        dets = self.read_units(ref, standing) if (in_battle and units) else []
        return Reads(in_battle, text, conf, t, el, hand, ready, nxt, hp, dets)


def main(argv=None) -> int:
    """Read recorded frames and print what each reader saw (``--frames DIR`` of record.py PNGs)."""
    import argparse
    import time
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--deck", default="x_bow,tesla,knight,archers,fireball,skeletons,electro_spirit,the_log")
    ap.add_argument("--every", type=int, default=1, help="read every Nth frame")
    a = ap.parse_args(argv)
    from PIL import Image
    p = Perception(a.deck.split(","))
    files = sorted(a.frames.glob("frame_*.png"))[:: a.every]
    for f in files:
        img = np.asarray(Image.open(f).convert("RGB"))
        t0 = time.perf_counter()
        r = p.read(img)
        ms = (time.perf_counter() - t0) * 1000
        u = ",".join(f"{'m' if d.side == 0 else 'e'}:{d.bab}@{d.x * 18:.1f},{d.y * 32:.1f}" for d in r.units)
        print(f"{f.name} {ms:5.0f}ms battle={int(r.in_battle)} timer={r.timer_text}({r.timer_conf:.2f}) t={r.t_sec} "
              f"elixir={r.elixir} hand={r.hand} ready={[int(x) for x in r.ready]} next={r.next_card} hp={r.tower_hp} "
              f"units[{len(r.units)}]={u}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
