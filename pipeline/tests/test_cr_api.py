"""cr_api: merge keeps each battle once; the after-match pull reports the newest new battle and never raises."""
import queue

from pipeline.live import cr_api


def _battle(t, mine=1, theirs=0):
    return {"battleTime": t, "type": "PvP", "gameMode": {"name": "Ladder"},
            "team": [{"tag": "#ME", "crowns": mine, "trophyChange": 30, "cards": []}],
            "opponent": [{"tag": "#OP", "name": "op", "crowns": theirs, "cards": [{"name": "Goblin Barrel"}]}]}


def test_merge_dedups(tmp_path):
    store = tmp_path / "b.jsonl"
    assert cr_api.merge([_battle("20261221T1"), _battle("20261221T2")], store) == 2
    assert cr_api.merge([_battle("20261221T2"), _battle("20261221T3")], store) == 1
    assert len(store.read_text().splitlines()) == 3


def test_pull_after_match_reports_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(cr_api, "STORE", tmp_path / "b.jsonl")
    monkeypatch.setattr(cr_api.merge, "__defaults__", (tmp_path / "b.jsonl",))
    monkeypatch.setattr(cr_api, "battlelog", lambda tag: [_battle("20261221T1"), _battle("20261221T2", 0, 1)])
    q = queue.Queue()
    cr_api.pull_after_match("#ME", q, delay_s=0, tries=1, every_s=0)
    ev = q.get_nowait()
    assert ev["event"] == "battlelog" and ev["battleTime"] == "20261221T2" and ev["crowns"] == [0, 1]
    assert ev["opp_cards"] == ["Goblin Barrel"]


def test_pull_after_match_swallows_http_errors(monkeypatch):
    def boom(tag):
        raise SystemExit("HTTP 403: accessDenied.invalidIp")
    monkeypatch.setattr(cr_api, "battlelog", boom)
    q = queue.Queue()
    cr_api.pull_after_match("#ME", q, delay_s=0, tries=1, every_s=0)
    assert q.get_nowait()["event"] == "battlelog_error"
