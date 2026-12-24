from types import SimpleNamespace

import pipeline.live.foreground as FG
from pipeline.live.foreground import OFFICIAL_PKG, parse_focus


def test_official_and_private_copy():
    off = "  mCurrentFocus=Window{3b3c655 u0 com.supercell.clashroyale/com.supercell.titan.GameApp}"
    copy = "  mCurrentFocus=Window{8d8270c u0 nullsroyale.rel.free/com.supercell.clashroyale.GameApp}"
    assert parse_focus(off) == OFFICIAL_PKG
    assert parse_focus(copy) == "nullsroyale.rel.free"
    assert parse_focus("  mCurrentFocus=Window{ac9e11c u0 NotificationShade}") == "NotificationShade"
    assert parse_focus("nothing") is None


def test_null_section_then_real_focus():
    txt = "  mCurrentFocus=null\n  mFocusedApp=null\n  mCurrentFocus=Window{3b3c655 u0 com.supercell.clashroyale/x.GameApp}\n"
    assert parse_focus(txt) == OFFICIAL_PKG


def test_foreground_watch_asks_the_right_phone(monkeypatch):
    calls = []
    monkeypatch.setattr(FG.subprocess, "run", lambda cmd, **k: calls.append(cmd) or SimpleNamespace(stdout="mCurrentFocus=Window{1 u0 com.other.game/x}"))
    assert FG.foreground_package("adb", serial="B") == "com.other.game" and calls[-1][:3] == ["adb", "-s", "B"]
    FG.foreground_package("adb"); assert calls[-1][:2] == ["adb", "shell"]
