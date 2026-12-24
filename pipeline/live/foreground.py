"""Which app is in front on the phone. The live agent taps only while the official Clash Royale client is in the
foreground (OFFICIAL_PKG); anything else (another app, a private-server copy) and it decides and logs but never taps."""
from __future__ import annotations

import re
import subprocess
import threading
import time
from typing import Optional

OFFICIAL_PKG = "com.supercell.clashroyale"
_FOCUS = re.compile(r"mCurrentFocus=Window\{\S+ \S+ ([^/\s}]+)")


def parse_focus(dumpsys: str) -> Optional[str]:
    """``dumpsys window`` text -> the focused window's package (None if none). The package is the part before '/':
    a private-server copy keeps the official activity class name but has its own package. The first non-null focus
    of any display section counts."""
    m = _FOCUS.findall(dumpsys)       # one mCurrentFocus per display section; some read "null" (2026-12-21 result screen)
    return m[0] if m else None


def foreground_package(adb: str, timeout: float = 3.0, serial: Optional[str] = None) -> Optional[str]:
    try:
        out = subprocess.run([adb, *(["-s", serial] if serial else []), "shell", "dumpsys", "window"], capture_output=True, text=True,
                             timeout=timeout).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    return parse_focus(out)


class ForegroundWatch:
    """Background poll of the foreground package every ``every`` s; ``official()`` is True only if the last poll,
    no older than ``stale`` s, saw OFFICIAL_PKG."""

    def __init__(self, adb: str, every: float = 2.0, stale: float = 6.0, serial: Optional[str] = None):
        self.serial = serial             # which phone, when several are connected
        self.adb, self.every, self.stale = adb, every, stale
        self.pkg: Optional[str] = None
        self.t = 0.0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "ForegroundWatch":
        self.pkg, self.t = foreground_package(self.adb, **({"serial": self.serial} if self.serial else {})), time.monotonic()
        self._th.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            self.pkg, self.t = foreground_package(self.adb, **({"serial": self.serial} if self.serial else {})), time.monotonic()

    def official(self) -> bool:
        return self.pkg == OFFICIAL_PKG and time.monotonic() - self.t <= self.stale

    def stop(self) -> None:
        self._stop.set()
