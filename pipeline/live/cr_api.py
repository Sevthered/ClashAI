"""Supercell's official Clash Royale API: pull a player's battle log and keep every battle seen (the API returns
only the recent ones), so live matches get their real result, mode and the opponent's full deck.

Spec read 2026-12-21 from developer.clashroyale.com (logged in): base https://api.clashroyale.com/v1, header
``authorization: Bearer <JWT>``, the key is locked to the caller's public IPv4; a tag's '#' is URL-encoded '%23'.
``GET /players/{tag}/battlelog`` -> [Battle]: type (PATH_OF_LEGEND = Ranked, PVP = Trophy Road, FRIENDLY, ...),
battleTime ("20261221T183000.000Z"), gameMode {id, name}, leagueNumber, team[] / opponent[] PlayerBattleData
(tag, name, crowns, kingTowerHitPoints, princessTowersHitPoints, startingTrophies, trophyChange, elixirLeaked,
cards[] {name, id, level, evolutionLevel, elixirCost, ...}). Errors: ClientError {reason, message, type, detail}.

The key is read from ``~/.config/clashai/cr_api_key`` (or $CR_API_KEY_FILE) and never printed or written.

    python -m pipeline.live.cr_api --tag '#GJ820YYL8'            # pull, merge into data/live_logs/battlelog.jsonl
    python -m pipeline.live.cr_api --tag '#GJ820YYL8' --since 20261221T170000
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://api.clashroyale.com/v1"
KEY_FILE = Path(os.environ.get("CR_API_KEY_FILE", Path.home() / ".config" / "clashai" / "cr_api_key"))
STORE = Path(__file__).resolve().parents[2] / "data" / "live_logs" / "battlelog.jsonl"


def get(path: str) -> object:
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    req = urllib.request.Request(BASE + path, headers={"authorization": f"Bearer {key}", "accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            err = json.load(e)
        except Exception:
            err = {}
        raise SystemExit(f"HTTP {e.code}: {err.get('reason')} {err.get('message')}") from None


def battlelog(tag: str) -> list:
    return get(f"/players/{urllib.parse.quote(tag)}/battlelog")


def merge(battles: list, store: Path = STORE) -> int:
    """Append battles not stored yet (key: battleTime + both tags). Returns how many were new."""
    seen = set()
    if store.exists():
        for line in store.read_text(encoding="utf-8").splitlines():
            b = json.loads(line)
            seen.add(_key(b))
    new = [b for b in battles if _key(b) not in seen]
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as f:
        for b in sorted(new, key=lambda b: b["battleTime"]):
            f.write(json.dumps(b) + "\n")
    return len(new)


def _key(b: dict) -> tuple:
    return (b["battleTime"], tuple(p.get("tag") for p in b.get("team", [])),
            tuple(p.get("tag") for p in b.get("opponent", [])))


def summary(b: dict) -> str:
    me, op = b["team"][0], b["opponent"][0]
    res = "W" if me["crowns"] > op["crowns"] else "L" if me["crowns"] < op["crowns"] else "D"
    cards = ",".join(c["name"] for c in op.get("cards", []))
    return (f"{b['battleTime']} {b['type']:<15} {b.get('gameMode', {}).get('name', ''):<22} {res} "
            f"{me['crowns']}-{op['crowns']} trophies {me.get('trophyChange', '')} | opp {op.get('name', '')}: {cards}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--since", default="", help="print only battles at or after this battleTime prefix")
    a = ap.parse_args(argv)
    battles = battlelog(a.tag)
    n = merge(battles)
    print(f"{len(battles)} battles from the API, {n} new -> {STORE}")
    for b in sorted(battles, key=lambda b: b["battleTime"]):
        if b["battleTime"] >= a.since:
            print(summary(b))
    return 0


def pull_after_match(tag: str, out, delay_s: float = 15.0, tries: int = 4, every_s: float = 20.0) -> None:
    """For the agent, in a thread after each match: wait for the battle to reach the log, merge it, and ``out.put`` a
    dict {"event": "battlelog", ...} for the latest new battle (or {"event": "battlelog_error"}). Never raises."""
    import time
    time.sleep(delay_s)
    for _ in range(tries):
        try:
            battles = battlelog(tag)
            if merge(battles):
                b = max(battles, key=lambda b: b["battleTime"])
                me, op = b["team"][0], b["opponent"][0]
                out.put({"event": "battlelog", "battleTime": b["battleTime"], "type": b["type"],
                         "mode": b.get("gameMode", {}).get("name"), "crowns": [me["crowns"], op["crowns"]],
                         "trophyChange": me.get("trophyChange"), "opponent": op.get("name"),
                         "opp_cards": [c["name"] for c in op.get("cards", [])], "summary": summary(b)})
                return
        except BaseException as e:                      # get() exits on HTTP errors (403 when the IP changed)
            out.put({"event": "battlelog_error", "error": str(e)[:200]})
            return
        time.sleep(every_s)
    out.put({"event": "battlelog_error", "error": "no new battle in the log"})


if __name__ == "__main__":
    raise SystemExit(main())
