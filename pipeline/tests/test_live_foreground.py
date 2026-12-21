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
