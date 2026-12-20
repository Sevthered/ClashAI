"""Device geometry and touch control: board-frame plays -> taps on the phone.

A play is two taps, as a player makes it: the hand slot, then the board point. Board points are in the
board frame of ``pipeline/obs_contract.py`` (x across, y DOWN with me at the bottom, both in [0, 1]) and go
to the screen through ``clashrl.actions.BoardWarp`` built from the DEVICE profile, never a deck config.

``Controller`` does not decide what to play and does not check legality (elixir, deploy zone); it only
refuses points that are off the board or hand slots that do not exist, so a bad action cannot become a
tap somewhere else in the UI (shop buttons, purchases).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import yaml

from .. import obs_contract as OC
from .scrcpy_link import (ACTION_DOWN, ACTION_UP, MSG_COLLAPSE_PANELS, MSG_EXPAND_NOTIFICATION_PANEL,
                          touch_msg)

DEVICES = Path(__file__).resolve().parent / "devices"


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    width: int
    height: int
    hand_slots: tuple[tuple[float, float], ...]     # frame-normalised centres, left to right
    next_slot: Optional[tuple[float, float]]
    raw: Mapping[str, Any]                           # the whole yaml (BoardWarp reads env/sim from it)
    path: Path


def load_device(name_or_path: str | Path) -> DeviceProfile:
    p = Path(name_or_path)
    if not p.suffix:
        p = DEVICES / f"{p.name}.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    dev = d.get("device") or {}
    hand = d.get("hand") or {}
    slots = tuple((float(x), float(y)) for x, y in hand.get("slots") or ())
    if len(slots) != 4:
        raise ValueError(f"{p}: hand.slots needs 4 points, got {len(slots)}")
    env = d.get("env") or {}
    if not (env.get("my_towers") and env.get("enemy_towers")):
        raise ValueError(f"{p}: env.my_towers / env.enemy_towers are required; a device profile is a "
                         f"measurement, the affine fallback is not acceptable here")
    nxt = hand.get("next")
    return DeviceProfile(name=str(dev.get("name", p.stem)), width=int(dev["width"]), height=int(dev["height"]),
                         hand_slots=slots, next_slot=None if nxt is None else (float(nxt[0]), float(nxt[1])),
                         raw=d, path=p)


def device_warp(profile: DeviceProfile, deck: OC.Deck) -> Any:
    """``clashrl.actions.BoardWarp`` from the deck's own src dir (as ``obs_contract.board_warp``), built
    from the device profile. Pass it as ``obs_contract.from_live(..., warp=...)`` for live detections."""
    src = str(deck.src_dir)
    if src not in sys.path:
        sys.path.insert(0, src)
    from clashrl.actions import BoardWarp  # noqa: E402,PLC0415
    cfg = OC._Cfg(profile.raw)
    box = cfg.get("env", "arena_region")
    warp = BoardWarp(cfg, *[float(v) for v in box])
    if not warp.ok:
        raise ValueError(f"{profile.path}: BoardWarp did not accept the tower anchors")
    return warp


class Controller:
    """Taps through a scrcpy control channel.

    ``send``         -- ``ScrcpyLink.send``
    ``stream_size``  -- returns the CURRENT (width, height) of the video stream (``FrameSource.stream_size``);
                        touches are expressed in it and the server drops any other size
    ``sleep``        -- injectable for tests
    """

    def __init__(self, send: Callable[[bytes], None], stream_size: Callable[[], Optional[tuple[int, int]]],
                 profile: DeviceProfile, warp: Any, *, hold_s: float = 0.03, select_delay_s: float = 0.05,
                 sleep: Callable[[float], None] = time.sleep):
        self.send, self.stream_size, self.profile, self.warp = send, stream_size, profile, warp
        self.hold_s, self.select_delay_s, self.sleep = hold_s, select_delay_s, sleep

    def _px(self, fx: float, fy: float) -> tuple[int, int, int, int]:
        size = self.stream_size()
        if size is None:
            raise RuntimeError("no video session yet: the stream size is unknown")
        w, h = size
        if abs(w / h - self.profile.width / self.profile.height) > 0.01:
            raise ValueError(f"stream {w}x{h} does not have the aspect of the {self.profile.name} profile "
                             f"({self.profile.width}x{self.profile.height}); rotated or wrong device?")
        if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
            raise ValueError(f"frame point ({fx}, {fy}) is off screen")
        return min(int(round(fx * w)), w - 1), min(int(round(fy * h)), h - 1), w, h

    def tap_frame(self, fx: float, fy: float) -> tuple[int, int]:
        """Tap a frame-normalised screen point. Returns the stream pixel tapped."""
        x, y, w, h = self._px(fx, fy)
        self.send(touch_msg(ACTION_DOWN, x, y, w, h))
        self.sleep(self.hold_s)
        self.send(touch_msg(ACTION_UP, x, y, w, h))
        return x, y

    def board_to_frame(self, nx: float, ny: float) -> tuple[float, float]:
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            raise ValueError(f"board point ({nx}, {ny}) is off the board")
        return self.warp.board_to_frame(nx, ny)

    def play(self, slot: int, nx: float, ny: float) -> tuple[tuple[int, int], tuple[int, int]]:
        """Play hand ``slot`` (0-3, left to right) at board point (nx, ny). Validates both before any tap."""
        if not 0 <= slot < len(self.profile.hand_slots):
            raise ValueError(f"hand slot {slot} does not exist")
        target = self.board_to_frame(nx, ny)
        card = self.tap_frame(*self.profile.hand_slots[slot])
        self.sleep(self.select_delay_s)
        return card, self.tap_frame(*target)

    # system UI only: used by the latency probe because it changes the screen without touching the game
    def expand_notification_panel(self) -> None:
        self.send(bytes([MSG_EXPAND_NOTIFICATION_PANEL]))

    def collapse_panels(self) -> None:
        self.send(bytes([MSG_COLLAPSE_PANELS]))
