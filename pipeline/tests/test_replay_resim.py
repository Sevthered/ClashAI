"""Replay re-simulation (pipeline/replay_resim.py) -> corpus records -> pipeline.dataset rows.

    ROYALE_RUNTIME=unpinned-linux python -m pytest -q pipeline/tests/test_replay_resim.py

Needs RoyaleSim + royaleimitate; skips without them (the offline CI lane). A synthetic IL_Replay payload (the
dataset's own schema) is replayed, and the record must feed ``dataset.build_replay`` unchanged.
"""
from __future__ import annotations

import pytest

try:
    from pipeline.royale_env import RoyaleSelfPlayEnv  # noqa: F401
    from royaleimitate.replays import match_plan
except (ImportError, RuntimeError) as _exc:
    pytest.skip(f"needs the Royale runtime and royaleimitate: {_exc}", allow_module_level=True)

from pipeline import dataset as DS
from pipeline import replay_resim as R
from pipeline.obs_contract import load_deck

ICEBOW = ["tornado", "tesla", "ice-wizard", "x-bow", "rocket", "knight", "the-log", "skeletons"]
HOG = ["hog-rider", "musketeer", "cannon", "ice-golem", "ice-spirit", "skeletons", "fireball", "the-log"]


def _event(i, tick, side, card, x, y):
    return {"source_index": i, "replay_tick_20hz": tick, "side": side, "kind": "play_card", "card_key": card,
            "coordinates": {"native_world_units": {"x": x, "y": y}}}


def _payload(events, *, tower="tower-princess", level=11, crowns=(0, 0)):
    def player(deck, tag):
        return {"tag": tag, "deck": [{"card_key": c, "level": level} for c in deck],
                "tower_card": {"card_key": tower, "level": level},
                "source_final_tower_hp": {"king": 4824, "princess0": 3052, "princess1": 3052, "total": 10928}}
    return {"source": {"replay_tag": "0123456789abcdef0123456789abcdef"},
            "battle": {"team": {"crowns": crowns[0], "players": [player(ICEBOW, "player-1")]},
                       "opponent": {"crowns": crowns[1], "players": [player(HOG, "player-2")]}},
            "events": events}


# icebow (team, low y) defends at home; hog (opponent, high y) plays in its own half. Card order respects a deal.
EVENTS = [
    _event(0, 120, "team", "skeletons", 9000, 8000),
    _event(1, 160, "opponent", "ice-spirit", 9000, 24000),
    _event(2, 300, "team", "knight", 4000, 9000),
    _event(3, 340, "opponent", "musketeer", 14000, 27000),
    _event(4, 520, "team", "tesla", 9000, 10000),
]


@pytest.fixture(scope="module")
def env():
    e = R._make_env()
    yield e
    e.close()


@pytest.fixture(scope="module")
def record(env):
    catalogue = frozenset(c.name for c in env.core.cards())
    payload = _payload(EVENTS, crowns=(0, 0))
    plan = match_plan(payload, catalogue)
    assert not isinstance(plan, str), plan
    rec = R.resim(env, plan, R.side_facts(payload), seed=0)
    assert not isinstance(rec, str), rec
    return rec


def test_every_play_is_replayed_at_its_tick_and_side(record):
    log = record["log"]
    assert [(e["side"], e["card"], e["tick"]) for e in log] == [
        (0, "skeletons", 120), (1, "ice_spirit", 160), (0, "knight", 300), (1, "musketeer", 340), (0, "tesla", 520)]
    assert all(e["tick"] == e["tick_src"] for e in log)          # nothing waited for elixir here
    for e in log:
        assert e["accepted"] and len(e["hand_before"]) == 4
        assert R.vocab.engine_key(next(n for n in e["hand_before"] if R.vocab.engine_key(n) == e["card"])) == e["card"]


def test_units_land_where_the_replay_put_them(record, env):
    # the opponent's Musketeer was played at world (14000, 27000): high y = the opponent's own half, no flip
    play = next(pf for pf in record["play_frames"] if pf["play_index"] == 3)
    later = next(fr for fr in record["frames"] if fr["tick"] >= play["tick"] + 40)
    musk = [e for e in later["entities"] if e[3] == "Musketeer"]
    assert musk and musk[0][0] == 1 and musk[0][2] > 16000


def test_frames_are_regular_and_play_frames_carry_hands(record):
    ticks = [f["tick"] for f in record["frames"]]
    assert ticks[0] == 0 and all(b - a == R.RECORD_EVERY for a, b in zip(ticks, ticks[1:]))
    for pf in record["play_frames"]:
        assert {p["side"] for p in pf["players"]} == {0, 1}
        assert all(len(row) == 7 for row in pf["entities"])      # full frames keep `kind`
    for f in record["frames"]:
        assert all(len(row) == 6 for row in f["entities"])       # compact frames do not
        assert "players" not in f


def test_record_feeds_the_dataset_builder(record):
    deck = load_deck("icebow")
    assert DS.deck_sides(record, deck) == [0]
    rows, stats = DS._Rows(), {}
    DS.build_replay(record, deck, rows, 0, stats=stats)
    arrs = rows.arrays()
    assert stats.get("play_rows") == 3                           # skeletons, knight, tesla
    assert (arrs["y_gate"] == 1).sum() == 3 and (arrs["y_gate"] == 0).sum() > 0
    slots = [deck.slot_of(c) for c in ("skeletons", "knight", "tesla")]
    assert arrs["y_slot"][arrs["y_gate"] == 1].tolist() == slots
    # my-frame coordinates: the team plays at the bottom, so y in my frame = 1 - world_y / 32000
    xy = arrs["y_xy"][arrs["y_gate"] == 1]
    assert abs(float(xy[0][1]) - (1 - 8000 / 32000)) < 1e-6


def test_real_levels_and_result_are_kept(record):
    assert record["levels"]["cards"] == [[11] * 8, [11] * 8]
    assert record["expected"]["crowns_by_side"] == {"0": 0, "1": 0}
    agr = R.agreement(record)
    assert set(agr) == {"crowns_same", "tower_hp_mae", "complete"}


def test_unreplayable_matches_say_why(env):
    catalogue = frozenset(c.name for c in env.core.cards())
    other_tower = _payload(EVENTS, tower="tower-cannoneer")
    plan = match_plan(other_tower, catalogue)
    assert R.resim(env, plan, R.side_facts(other_tower)) == "tower troop is not the Princess"
    # an unaffordable burst (X-Bow then Rocket, 6 + 6 elixir, one tick apart) waits up to ELIXIR_SLACK ticks for
    # elixir, then is refused. (Ticks 100+: the engine refuses any play in the first ticks as TOO_EARLY.)
    broke = _payload([_event(0, 100, "team", "x-bow", 9000, 12000), _event(1, 101, "team", "rocket", 9000, 26000),
                      _event(2, 102, "team", "tornado", 9000, 20000)])
    plan = match_plan(broke, catalogue)
    assert not isinstance(plan, str)
    assert R.resim(env, plan, R.side_facts(broke)) == "play refused (code 13)"


def test_final_decks_carry_the_loaded_forms(env):
    catalogue = frozenset(c.name for c in env.core.cards())
    x30 = ["x-bow", "tesla-ev1", "knight-hero", "archers-ev1", "fireball", "skeletons", "electro-spirit", "the-log"]
    payload = _payload([_event(0, 120, "team", "skeletons", 9000, 8000)])
    payload["battle"]["team"]["players"][0]["deck"] = [{"card_key": c, "level": 11} for c in x30]
    plan = match_plan(payload, catalogue)
    rec = R.resim(env, plan, R.side_facts(payload))
    assert not isinstance(rec, str), rec
    mine = rec["final_decks"]["0"]
    assert {"Tesla@evolution", "Archer@evolution", "Knight@hero"} <= set(mine), mine
    assert DS.deck_sides(rec, load_deck("xbow30")) == [0]


def test_both_datasets_final_tower_hp_is_read():
    """Review 2026-12-22: the parent dataset's field has another name, so 216,750 records had no real tower HP."""
    old = {"source_final_tower_hp": {"king": 1, "princess0": 2, "princess1": 3, "total": 6}}
    parent = {"final_tower_hitpoints": {"king": 1, "princess_left": 2, "princess_right": 3, "total": 6}}
    assert R.final_tower_hp(old) == R.final_tower_hp(parent) == {"king": 1, "princess0": 2, "princess1": 3, "total": 6}
    assert R.final_tower_hp({}) == {}


def test_a_random_deal_is_valid_and_not_always_the_first():
    import random
    deck, plays = list("abcdefgh"), ["c", "e", "a", "h", "d", "c"]
    deals = [R.random_deal(deck, plays, random.Random(i)) for i in range(60)]
    for d in deals:
        held, queue = set(d[:4]), d[4:]
        for c in plays:
            assert c in held
            held.remove(c)
            queue.append(c)
            held.add(queue.pop(0))
    assert 0.2 < sum("b" in d[:4] for d in deals) / 60 < 0.8       # b is never played: in the hand about half the time
    assert R.random_deal(deck, ["a", "a"], random.Random(0)) is None


def test_ability_presses_are_replayed(env):
    """A hero Knight's button is pressed at the recorded tick once he stands; a press with no hero is counted."""
    catalogue = frozenset(c.name for c in env.core.cards())
    payload = _payload([_event(0, 120, "team", "knight", 9000, 12000)])
    payload["battle"]["team"]["players"][0]["deck"] = [
        {"card_key": c + ("-hero" if c == "knight" else ""), "level": 11} for c in ICEBOW]
    payload["events"] += [{"source_index": 5, "replay_tick_20hz": t, "side": side, "kind": "activate_ability"}
                          for t, side in ((300, "team"), (320, "opponent"))]
    plan = R.redeal(match_plan(payload, catalogue), 0)
    rec = R.resim(env, plan, R.side_facts(payload), press=R.presses(payload), real_seconds=180.0)
    assert not isinstance(rec, str), rec
    assert [(s, due) for s, _, due, _ in rec["presses"]] == [(0, 300)] and rec["resim"]["presses_missed"] == 1
    assert rec["expected"]["seconds"] == 180.0 and [e["card"] for e in rec["log"]] == ["knight"]


def test_a_button_that_is_not_ready_does_not_hold_up_the_other_side(env):
    """Review 2026-12-24: one queue for both sides, so a press with no hero behind it delayed the opponent's ready one by up to PRESS_SLACK ticks."""
    catalogue = frozenset(c.name for c in env.core.cards())
    payload = _payload([_event(0, 120, "opponent", "knight", 9000, 20000)])
    payload["battle"]["opponent"]["players"][0]["deck"] = [{"card_key": c + ("-hero" if c == "knight" else ""), "level": 11} for c in ICEBOW]
    payload["battle"]["team"]["players"][0]["deck"] = [{"card_key": c, "level": 11} for c in HOG]
    payload["events"] += [{"source_index": 5, "replay_tick_20hz": t, "side": side, "kind": "activate_ability"} for t, side in ((300, "team"), (301, "opponent"))]
    rec = R.resim(env, R.redeal(match_plan(payload, catalogue), 0), R.side_facts(payload), press=R.presses(payload), real_seconds=180.0)
    assert not isinstance(rec, str), rec
    assert [(s, t - due <= 1) for s, t, due, _ in rec["presses"]] == [(1, True)] and rec["resim"]["presses_missed"] == 1


def test_deck_matching_uses_base_keys():
    deck = load_deck("icebow")
    names = ["Tornado", "Tesla", "IceWizard", "Xbow", "Rocket", "Knight", "Log", "Skeletons"]
    assert R.deck_matches(names, deck)
    assert not R.deck_matches(names[:7] + ["Fireball"], deck)


def test_gzip_records_round_trip_through_the_corpus_reader(record, tmp_path):
    import gzip
    import json
    (tmp_path / "replay_a.json").write_text(json.dumps({"tag": "a"}), encoding="utf-8")
    with gzip.open(tmp_path / "replay_b.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(record, fh)
    with gzip.open(tmp_path / "replay_a.json.gz", "wt", encoding="utf-8") as fh:   # same tag twice: read once
        json.dump({"tag": "a"}, fh)
    files = DS.corpus_files(tmp_path)
    assert [f.name for f in files] == ["replay_a.json", "replay_b.json.gz"]
    assert DS.read_record(files[1])["tag"] == record["tag"]


def _write_records(tmp_path, recs):
    import gzip
    import json
    for i, rec in enumerate(recs):
        rec = {**rec, "tag": f"{rec['tag']}{i}"}
        with gzip.open(tmp_path / f"replay_{rec['tag']}.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(rec, fh)


def test_gen_dataset_keeps_only_the_reference_deck_sides(record, env, tmp_path):
    import json
    import numpy as np
    from pipeline import dataset_gen as G
    catalogue = frozenset(c.name for c in env.core.cards())
    hog_vs_hog = _payload([_event(0, 120, "team", "ice-spirit", 9000, 8000)])
    hog_vs_hog["battle"]["team"]["players"][0]["deck"] = [{"card_key": c, "level": 11} for c in HOG]
    other = R.resim(env, match_plan(hog_vs_hog, catalogue), R.side_facts(hog_vs_hog))
    assert not isinstance(other, str), other
    _write_records(tmp_path, [record, other])
    full = G.build([tmp_path], tmp_path / "all.npz", grid="floor", workers=1, log=None)
    vocab_file = tmp_path / "all.json"
    # the fixed vocabulary is a superset with a card these replays never use: ids must follow it, not the data
    meta = json.loads(vocab_file.read_text(encoding="utf-8"))
    meta["card_vocab"] = ["<pad>", "aaa-not-a-card"] + meta["card_vocab"][1:]
    vocab_file.write_text(json.dumps(meta), encoding="utf-8")
    s = G.build([tmp_path], tmp_path / "ref.npz", grid="floor", workers=1, log=None, ref_deck="icebow",
                only_ref=True, vocab_from=vocab_file)
    assert full["replays"] == 2 and s["replays"] == 1 and s["skipped"] == {"no_ref_side": 1}
    z = np.load(tmp_path / "ref.npz", allow_pickle=False)
    zmeta = json.loads(str(z["meta"]))
    assert zmeta["card_vocab"] == meta["card_vocab"]
    assert set(z["side"].tolist()) == {0}                         # icebow is the team side; hog rows dropped
    vocab = zmeta["card_vocab"]
    played = [vocab[c] for c in z["y_card"][z["y_gate"] == 1]]
    assert played == ["skeletons", "knight", "tesla"]
    deck = sorted(vocab[c] for c in z["deck_card"][0])
    assert deck == sorted(ICEBOW)
    assert (z["v3val"] == ((z["split"] == 1) & (z["side"] == 0))).all()


def test_gen_dataset_skips_replays_with_cards_outside_a_fixed_vocab(record, tmp_path):
    import json
    from pipeline import dataset_gen as G
    _write_records(tmp_path, [record])
    vocab_file = tmp_path / "v.json"
    vocab_file.write_text(json.dumps({"card_vocab": ["<pad>", "knight", "tesla"]}), encoding="utf-8")
    import pytest as _pt
    with _pt.raises(SystemExit):                                  # no rows left: the builder refuses
        G.build([tmp_path], tmp_path / "x.npz", grid="floor", workers=1, log=None, vocab_from=vocab_file)


def test_the_four_cards_missing_from_royaleimitates_map_now_replay(env):
    catalogue = frozenset(c.name for c in env.core.cards())
    R.extend_card_names()
    deck = ["minion-giant", "spirit-empress", "void", "rune-giant", "knight", "skeletons", "fireball", "the-log"]
    payload = _payload([_event(0, 120, "team", "skeletons", 9000, 8000)])
    payload["battle"]["team"]["players"][0]["deck"] = [{"card_key": c, "level": 11} for c in deck]
    plan = match_plan(payload, catalogue)
    assert not isinstance(plan, str), plan
    rec = R.resim(env, plan, R.side_facts(payload))
    assert not isinstance(rec, str), rec
    assert {"MinionGiant", "MergeMaiden", "DarkMagic", "GiantBuffer"} <= {n.split("@")[0] for n in rec["final_decks"]["0"]}
