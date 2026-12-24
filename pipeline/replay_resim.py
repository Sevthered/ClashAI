"""Human replays re-simulated in RoyaleSim -> corpus records for ``pipeline.dataset``.

    python -m pipeline.replay_resim --deck icebow --out scratchpad/gauntlet/ext/corpus_v3/icebow

Records are written gzip-compressed (``replay_<tag>.json.gz``, ~10x smaller; the all-deck corpus is ~16 GB raw) through a
``.part`` file renamed on completion, so an interrupted run never leaves a truncated record.
    python -m pipeline.replay_resim --deck all --limit 2000 --workers 8 --out <dir>

Source: the IL_Replay dataset (Hugging Face ``A1A2CV3/IL_Replay_1115``: 156,160 top-ladder battles, Nov 2026, RoyaleAPI
replays; download it into ``data/il_replay_1115``). It holds each match's two decks, card levels, real result, final
tower HP and every card play (20 Hz tick, arena position), but NO game state, seed or opening hand. This module rebuilds
the state by playing the match again in RoyaleSim and records what ``pipeline.dataset.build_replay`` reads:

* ``frames``       -- a compact list-encoded frame every ``record_every`` ticks (``obs_contract.from_engine``'s on-disk
                      format: entities ``[side, x, y, name, hp, max_hp]``, towers ``[side, type, lane, x, y, hp, max_hp]``,
                      ``elixir[2]``), snapshotted BEFORE that tick's plays act;
* ``play_frames``  -- the full frame (entities with their 7th ``kind`` column, both players' hand and next) just before
                      each accepted play;
* ``log``          -- one entry per accepted play: side, tick, card (vocab key), x, y, ``hand_before``;
* ``final_decks``  -- each side's 8 engine names in deal order (``next`` indexes it), with the loaded form
                      (``Knight@hero``, ``Tesla@evolution``) that ``dataset_gen`` reads card forms from;
* ``expected``     -- the REAL result (crowns, final tower HP) for the value head; ``resim`` -- the engine's own result,
                      so how faithfully a match replayed is measurable (``agreement``).

Replay rules (the deal and the card mapping are RoyaleImitate's, MIT: ``royaleimitate.replays.match_plan``):

* the deal: an order under which every play was in hand; no order -> skipped;
* each card is played at its recorded tick in the dataset's absolute world units (1,000 per tile, the team side at
  low y -- the same frame as the engine, so no flip); a play the engine refuses for elixir is retried every tick
  for up to ``elixir_slack`` ticks (the real and simulated elixir drift a little), any other refusal skips the match;
* real card and tower levels are loaded (``reset(levels=)``); decked evolutions and heroes are loaded
  (``forms_mode`` "deck"; a form this RoyaleSim build refuses falls back to the base card, listed in
  ``meta.form_fallbacks``). Measured on 400 matches: crowns agreement 55.0% -> 56.8%, tower-HP error 1031 -> 941.
* ability presses are replayed (2026-12-23): at the recorded tick the first ready button of that side is pressed (the
  dataset does not say which hero), retried for ``PRESS_SLACK`` ticks. Without them 89% of matches missed ~3 presses;
  with them crowns agreed in 67.4% of 919 matches against 58.4%;
* the opening hand is a random valid deal (``random_deal``): the first valid one put every evolution and hero in hand;
* crown towers other than the Princess are skipped (the stock engine only fields the Princess);
* the engine's match can END before the real one (its crowns differ at 3:00, so no overtime): the record keeps the
  part that was replayed, and ``resim.plays_not_replayed`` says how many plays were left.

Fidelity (first 200 matches, 2026-12-20): replays DIVERGE from the real match as it goes -- the engine's crowns
matched the real ones in 61% of completed matches. Early-match states are the trustworthy part; ``agreement`` is
kept per record so the dataset can be filtered or weighted by it.
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import multiprocessing as mp
import random
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from . import vocab
from .obs_contract import Deck, load_deck

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "il_replay_1115"
RECORD_EVERY = 20
ELIXIR_SLACK = 40
PRESS_SLACK = 20
NOT_ENOUGH_ELIXIR = 13                # royale_env.NOT_ENOUGH_ELIXIR (not imported: that module needs the engine)
PRINCESS = "tower-princess"
_FORM_TAG = {"-ev1": "@evolution", "-hero": "@hero"}     # dataset card-key suffix -> RoyaleSelfPlayEnv deck-name suffix


# ------------------------------------------------------------------------------------------------------
# dataset side (no engine needed)
# ------------------------------------------------------------------------------------------------------
def payloads(data_dir: Path = DATA) -> Iterator[dict[str, Any]]:
    """Every match's parsed ``payload_json``, shard by shard, in the dataset's order."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    parts = sorted(Path(data_dir).glob("replays/*.parquet"))
    if not parts:
        raise FileNotFoundError(f"{data_dir} holds no replays/*.parquet: download IL_Replay_1115 there first")
    for part in parts:
        for batch in pq.ParquetFile(part).iter_batches(columns=["payload_json"], batch_size=256):
            for text in batch.column(0).to_pylist():
                yield json.loads(text)


# Replay card keys RoyaleImitate 0.2.18's ``replay_cards.json`` lacks, though RoyaleSim 0.1.73's catalogue holds the
# card (research D9, 2026-12-21: these four made 16.4% of 10k IL_Replay matches "card not in the catalogue"). The
# engine names are the ones pipeline.vocab already maps (MergeMaiden -> spirit_empress, DarkMagic -> void, ...).
# Engine costs as loaded: MinionGiant 4, MergeMaiden 6, DarkMagic 5, GiantBuffer 4 (Void's live cost unconfirmed).
EXTRA_CARD_NAMES = {"minion-giant": "MinionGiant", "spirit-empress": "MergeMaiden", "void": "DarkMagic",
                    "rune-giant": "GiantBuffer"}


def extend_card_names() -> dict[str, str]:
    """RoyaleImitate's replay-key -> engine-name map with ``EXTRA_CARD_NAMES`` added (idempotent; existing entries
    win). ``match_plan`` reads the same dict object, so this covers it too."""
    from royaleimitate.replays import CARD_NAMES  # noqa: PLC0415
    for k, v in EXTRA_CARD_NAMES.items():
        CARD_NAMES.setdefault(k, v)
    return CARD_NAMES


def side_facts(payload: dict) -> dict[int, dict[str, Any]]:
    """Per side (0 = team, 1 = opponent): engine-name -> card level, tower card + level, real crowns, real final tower HP."""
    from royaleimitate.replays import base_key  # noqa: PLC0415
    CARD_NAMES = extend_card_names()
    out = {}
    for side, key in ((0, "team"), (1, "opponent")):
        block = payload["battle"][key]
        player = block["players"][0]
        levels = {CARD_NAMES.get(base_key(c["card_key"])): int(c.get("level") or 11) for c in player["deck"]}
        forms = [c["card_key"] for c in player["deck"] if base_key(c["card_key"]) != c["card_key"]]
        form_of = {CARD_NAMES.get(base_key(c["card_key"])): _FORM_TAG[suf] for c in player["deck"]
                   for suf in _FORM_TAG if c["card_key"].endswith(suf)}
        tower = player.get("tower_card") or {}
        out[side] = {"levels": levels, "forms": forms, "form_of": form_of, "tower": tower.get("card_key", PRINCESS),
                     "tower_level": int(tower.get("level") or 11), "crowns": int(block.get("crowns", 0)),
                     "tower_hp": final_tower_hp(player)}
    return out


def final_tower_hp(player: dict) -> dict[str, int]:
    """Real final tower HP as {king, princess0, princess1, total}: IL_Replay_1115 calls it ``source_final_tower_hp``, the
    parent dataset ``final_tower_hitpoints`` with ``princess_left`` / ``princess_right`` (review 2026-12-22: only the
    first was read, so 216,750 records had none)."""
    hp = dict(player.get("source_final_tower_hp") or player.get("final_tower_hitpoints") or {})
    for old, new in (("princess_left", "princess0"), ("princess_right", "princess1")):
        if old in hp:
            hp[new] = hp.pop(old)
    return hp


def presses(payload: dict) -> list[tuple[int, int]]:
    """Every ability press as (tick, side), in time order."""
    return sorted((int(e["replay_tick_20hz"]), 0 if e["side"] == "team" else 1)
                  for e in payload["events"] if e["kind"] == "activate_ability")


def random_deal(deck: list[str], plays: list[str], rng: random.Random) -> Optional[list[str]]:
    """A uniformly random order of ``deck`` (4 in hand, 4 queued) under which every card of ``plays`` is in hand when
    played, or None."""
    orders = [(h, q) for h in itertools.combinations(deck, 4)
              for q in itertools.permutations([c for c in deck if c not in h])]
    rng.shuffle(orders)
    for hand, queue in orders:
        held, waiting = set(hand), deque(queue)
        for card in plays:
            if card not in held:
                break
            held.remove(card)
            waiting.append(card)
            held.add(waiting.popleft())
        else:
            return [*hand, *queue]
    return None


def redeal(plan, seed: int):
    """``plan`` with each side's deal replaced by a random valid one (deterministic in the replay tag and ``seed``)."""
    rng = random.Random(f"{plan.tag}:{seed}")
    decks = tuple(random_deal(sorted(plan.decks[s]), [p.card for p in plan.plays[s]], rng) for s in (0, 1))
    return plan._replace(decks=decks)


def deck_matches(names: Iterable[str], deck: Deck) -> bool:
    """The engine names are exactly this deck's 8 cards (base keys; ``dataset.deck_sides``' rule)."""
    names = list(names)
    return len(names) == 8 and sorted(deck.slot_of(vocab.engine_key(n)) for n in names) == list(range(8))


# ------------------------------------------------------------------------------------------------------
# engine side
# ------------------------------------------------------------------------------------------------------
def _lane(x: float) -> Optional[str]:
    return "L" if x < 9000 else "R"


def to_frame(raw: dict, *, full: bool = False) -> dict:
    """``RoyaleSelfPlayEnv.raw()`` -> the list-encoded frame ``from_engine`` reads from disk. ``full`` keeps each
    entity's ``kind`` (7th column, 12 = deploying) and both players' hand (names by hand index) and ``next``."""
    ents = []
    for e in raw.get("entities") or []:
        row = [int(e["side"]), float(e["x"]), float(e["y"]), str(e["name"]), int(e["hp"]), int(e["max_hp"])]
        if full:
            row.append(int(e.get("kind", 0)))
        ents.append(row)
    towers = [[int(t["side"]), t["type"], None if t["type"] == "king" else _lane(float(t["x"])),
               float(t["x"]), float(t["y"]), int(t["hp"]), int(t["max_hp"])]
              for t in (raw.get("episode") or {}).get("crown_towers") or []]
    players = {int(p["side"]): p for p in raw.get("players") or []}
    out = {"tick": int(raw["tick"]), "entities": ents, "towers": towers,
           "elixir": [float(players.get(s, {}).get("elixir_exact", 0.0)) for s in (0, 1)]}
    if full:
        out["players"] = [{"side": s, "hand": hand_names(raw, s), "next": players.get(s, {}).get("next_deck_index")}
                          for s in (0, 1)]
    return out


def hand_names(raw: dict, side: int) -> list[Optional[str]]:
    p = next((p for p in raw.get("players") or [] if int(p["side"]) == side), None)
    hand: list[Optional[str]] = [None] * 4
    for h in (p or {}).get("hand") or []:
        hand[int(h["hand_index"])] = h["name"]
    return hand


_FORM_SUFFIX = {1: "@evolution", 2: "@hero"}


def _decked_names(env, names, side: int) -> list[str]:
    """Engine names in deal order, each with the form the engine actually LOADED (``Knight@hero``): the spelling
    ``dataset_gen`` reads card forms from. Base mode, or a form that fell back, keeps the plain name."""
    loaded = (getattr(env, "loaded_forms", None) or {}).get(side) if getattr(env, "forms_mode", "base") == "deck" else None
    if not loaded:
        return list(names)
    return [n + _FORM_SUFFIX.get(int(f), "") for n, f in zip(names, loaded)]


def _tower_hp(raw: dict, side: int) -> dict[str, int]:
    """Final tower HP in the dataset's shape. A destroyed tower may be missing from the engine's list: it counts 0."""
    towers = [t for t in raw["episode"]["crown_towers"] if int(t["side"]) == side]
    king = max([max(0, int(t["hp"])) for t in towers if t["type"] == "king"], default=0)
    princess = sorted((max(0, int(t["hp"])) for t in towers if t["type"] != "king"), reverse=True)
    princess = (princess + [0, 0])[:2]
    return {"king": king, "princess0": princess[0], "princess1": princess[1], "total": king + sum(princess)}


def resim(env, plan, facts: dict, *, seed: int = 0, record_every: int = RECORD_EVERY,
          elixir_slack: int = ELIXIR_SLACK, tick_offset: int = 0,
          press: Iterable[tuple[int, int]] = (), real_seconds: Optional[float] = None,
          data_i: Optional[int] = None) -> dict | str:
    """Replay one ``royaleimitate.replays.MatchPlan`` in ``env`` (a ``RoyaleSelfPlayEnv`` with ``warmup_ticks=0``).
    ``tick_offset`` is added to every recorded play tick (RoyaleSim deploys at once; if the dataset's tick is the tap,
    the real card landed later). ``press``: ability presses (tick, side). ``real_seconds``: the real match length and
    ``data_i``: the page's side index (0: princess0 is the left tower in engine x, 1: the right one, when both stand), both
    kept in ``expected``. Returns the corpus record, or why the match could not be replayed."""
    if tick_offset:
        plan = plan._replace(plays=tuple([p._replace(tick=max(0, p.tick + tick_offset)) for p in seat]
                                         for seat in plan.plays))
    for s in (0, 1):
        if facts[s]["tower"] != PRINCESS:
            return "tower troop is not the Princess"
    levels = {"cards": [[facts[s]["levels"].get(n, 11) for n in plan.decks[s]] for s in (0, 1)],
              "towers": [facts[s]["tower_level"] for s in (0, 1)]}
    if getattr(env, "forms_mode", "base") == "deck":    # evolutions / heroes as decked (the engine falls back per card)
        decks = [[n + facts[s].get("form_of", {}).get(n, "") for n in plan.decks[s]] for s in (0, 1)]
    else:
        decks = [list(plan.decks[0]), list(plan.decks[1])]
    env.reset(decks[0], decks[1], seed=seed, levels=levels, dealt=True)
    pending = [deque(plan.plays[0]), deque(plan.plays[1])]
    frames, play_frames, log = [], [], []
    next_frame, retries = 0, 0
    to_press = [deque((t + tick_offset, s) for t, s in press if s == k) for k in (0, 1)]      # per side: a late button must not hold up the other's
    pressed, press_missed = [], 0
    while not env.done:
        t = env.tick
        if t >= next_frame:
            frames.append(to_frame(env.raw()))
            next_frame = t - (t % record_every) + record_every
        retrying = False
        for queue in to_press:
            while queue and queue[0][0] <= t:
                due_t, side = queue[0]
                button = env.ready_button(side)
                if button is not None and env.eng.act(side=side, ability_button=button)["accepted"]:
                    pressed.append([side, t, due_t, button])
                elif t - due_t < PRESS_SLACK:
                    retrying = True
                    break
                else:
                    press_missed += 1
                queue.popleft()
        for side in (0, 1):
            q = pending[side]
            if not q or q[0].tick > t:
                continue
            play = q[0]
            raw = env.raw()
            hand = hand_names(raw, side)
            if play.card not in hand:
                return "card not in hand"
            r = env.act(side, env.decks[side].index(play.card), play.x, play.y)
            if r["accepted"]:
                i = len(log)
                pf = to_frame(raw, full=True)
                pf["play_index"] = i
                play_frames.append(pf)
                log.append({"side": side, "tick": t, "tick_src": play.tick, "play_index": i,
                            "card": vocab.engine_key(play.card),
                            "x": play.x, "y": play.y, "accepted": True, "hand_before": hand})
                q.popleft()
            elif r["result_code"] == NOT_ENOUGH_ELIXIR and t - play.tick < elixir_slack:
                retrying = True
                retries += 1
            else:
                return f"play refused (code {r['result_code']})"
        # next stop: the next frame, the next due play, or one tick while a play waits for elixir
        due = [q[0].tick for q in pending if q] + [q[0][0] for q in to_press if q]
        stop = min([next_frame] + [max(d, t + 1) for d in due])
        env.advance_to(t + 1 if retrying else stop)
    # The engine's match can end before the real one did (different crowns at 3:00 -> no overtime): the plays left
    # cannot be replayed. The record keeps what was replayed and says how much is missing.
    left = sum(len(q) for q in pending)
    end = env.raw()
    st = env.core.state()
    return {
        "tag": plan.tag, "source": "IL_Replay_1115", "record_every": record_every,
        "final_decks": {str(s): _decked_names(env, plan.decks[s], s) for s in (0, 1)},
        "levels": levels,
        "frames": frames, "play_frames": play_frames, "log": log, "presses": pressed,
        "expected": {"crowns_by_side": {str(s): facts[s]["crowns"] for s in (0, 1)},
                     "tower_hp_by_side": {str(s): facts[s]["tower_hp"] for s in (0, 1)},
                     "seconds": real_seconds, "data_i": data_i},
        "resim": {"crowns_by_side": {str(s): int(st.players[s].crowns) for s in (0, 1)},
                  "tower_hp_by_side": {str(s): _tower_hp(end, s) for s in (0, 1)},
                  "end_tick": int(env.tick), "elixir_retries": retries, "seed": seed,
                  "plays_not_replayed": left, "presses_missed": press_missed + sum(map(len, to_press)), "tick_offset": tick_offset},
        "meta": {"forms_mode": getattr(env, "forms_mode", "base"), "decked_forms": {str(s): facts[s]["forms"] for s in (0, 1)},
                 "form_fallbacks": [list(f) for f in (getattr(env, "form_fallbacks", None) or [])]},
    }


def agreement(rec: dict) -> dict[str, Any]:
    """How faithfully a match replayed: same crowns per side, and the mean |real - sim| final tower HP (per tower)."""
    exp, sim = rec["expected"], rec["resim"]
    crowns_same = all(int(exp["crowns_by_side"][s]) == int(sim["crowns_by_side"][s]) for s in ("0", "1"))
    errs = []
    for s in ("0", "1"):
        real, got = exp["tower_hp_by_side"][s], sim["tower_hp_by_side"][s]
        if not real:
            continue
        errs.append(abs(int(real.get("king", 0)) - int(got["king"])))
        # which princess the dataset calls 0 or 1 is not documented: compare the pair sorted
        rp = sorted((int(real.get("princess0", 0)), int(real.get("princess1", 0))), reverse=True)
        gp = sorted((int(got["princess0"]), int(got["princess1"])), reverse=True)
        errs += [abs(a - b) for a, b in zip(rp, gp)]
    return {"crowns_same": crowns_same, "tower_hp_mae": (sum(errs) / len(errs)) if errs else None,
            "complete": int(sim.get("plays_not_replayed", 0)) == 0}


# ------------------------------------------------------------------------------------------------------
# batch driver
# ------------------------------------------------------------------------------------------------------
def _make_env(forms_mode: str = "deck"):
    from pipeline.royale_env import RoyaleSelfPlayEnv  # noqa: PLC0415
    return RoyaleSelfPlayEnv(warmup_ticks=0, forms_mode=forms_mode)


def _work(job: tuple[int, dict, Optional[str], str]) -> tuple[str, Optional[dict]]:
    """One match in a worker: (reason or "ok", agreement)."""
    index, payload, deck_name, out = job
    from royaleimitate.replays import match_plan  # noqa: PLC0415
    extend_card_names()
    env = _work.env if hasattr(_work, "env") else None
    if env is None:
        env = _work.env = _make_env()
        _work.catalogue = frozenset(c.name for c in env.core.cards())
    plan = match_plan(payload, _work.catalogue)
    if isinstance(plan, str):
        return plan, None
    if deck_name and deck_name != "all":
        deck = load_deck(deck_name)
        if not any(deck_matches(d, deck) for d in plan.decks):
            return "not the deck", None
    done = Path(out) / f"replay_{plan.tag}.json"
    if done.is_file() or done.with_name(done.name + ".gz").is_file():
        return "already written", None                      # resume: an earlier run wrote it
    rec = resim(env, redeal(plan, 0), side_facts(payload), seed=index, press=presses(payload),
                real_seconds=float(payload["replay"]["duration"]["timeline_seconds"]),
                data_i=next((e["source_fields"].get("data_i") for e in payload["events"] if e["kind"] == "play_card"), None))
    if isinstance(rec, str):
        return rec, None
    agr = agreement(rec)
    rec["agreement"] = agr
    path = Path(out) / f"replay_{rec['tag']}.json.gz"
    tmp = path.with_name(path.name + ".part")             # a crash mid-write leaves no truncated record behind
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
        json.dump(rec, fh, separators=(",", ":"))
    tmp.replace(path)
    return "ok", agr


def run(data_dir: Path, out: Path, *, deck: str = "all", limit: int = 0, workers: int = 1,
        log=sys.stderr) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    reasons: Counter[str] = Counter()
    crowns_same = 0
    maes: list[float] = []
    t0 = time.time()

    def jobs() -> Iterator[tuple]:
        for i, p in enumerate(payloads(data_dir)):
            yield i, p, deck, str(out)

    def tally(res) -> bool:
        nonlocal crowns_same
        reason, agr = res
        reasons[reason] += 1
        if agr is not None:
            crowns_same += int(agr["crowns_same"])
            if agr["tower_hp_mae"] is not None:
                maes.append(agr["tower_hp_mae"])
        seen = sum(reasons.values())
        if log and seen % 2000 == 0:
            print(f"[resim] {seen} seen, {reasons['ok']} written, {time.time() - t0:.0f}s", file=log, flush=True)
        return bool(limit) and reasons["ok"] >= limit

    if workers <= 1:
        for job in jobs():
            if tally(_work(job)):
                break
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            for res in pool.imap_unordered(_work, jobs(), chunksize=16):
                if tally(res):
                    pool.terminate()
                    break
    ok = reasons["ok"]
    summary = {"deck": deck, "written": ok, "seen": sum(reasons.values()), "seconds": round(time.time() - t0, 1),
               "skipped": {k: v for k, v in reasons.most_common() if k != "ok"},
               "crowns_same_rate": round(crowns_same / ok, 4) if ok else None,
               "tower_hp_mae_mean": round(sum(maes) / len(maes), 1) if maes else None}
    (out / "_resim_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, required=True, help="corpus folder (replay_<tag>.json files)")
    ap.add_argument("--deck", default="all", help="a pipeline/decks name (icebow, hogeq) or 'all'")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many matches written (0 = all)")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.data, a.out, deck=a.deck, limit=a.limit, workers=a.workers), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
