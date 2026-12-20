"""Scripted smoke test for a real match: does a play land where the board frame says it should?

    python -m pipeline.live.smoke                      # 3 plays of hand slot 0 at the default tile
    python -m pipeline.live.smoke --dry-run            # read the HUD and report, never tap
    python -m pipeline.live.smoke --plays 5 --slot 1 --at 0.5,0.703 --out /tmp/smoke

Start a Training Camp match yourself (the script never navigates menus); then the script waits until the
HUD says "in a match", elixir >= --min-elixir and the hand slot holds a card, plays it at the board point,
and checks the play took: within --settle seconds the slot goes empty (the played card leaves; the next
one arrives about a second later) or the elixir bar drops. The bar shows whole pips, so a 1-elixir card
can be invisible on it; the emptied slot is the primary signal. It stops at once if the match HUD goes
away (match over, a menu opened) and it never taps unless the frame it just read is a match.

The default point (0.5, 0.703) is tile row 22 (counted from the enemy back wall) at the board's centre
line: my half, in front of the king tower, clear of every tower footprint, so any card in the deck --
troop, building or spell -- is legal there. It is a placement check, not a strategy.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .hud import HudRead, HudReader

DEFAULT_AT = (0.5, 22.5 / 32.0)


@dataclass
class PlayCheck:
    index: int
    elixir_before: float
    elixir_after: Optional[float]
    card_change: float             # mean abs pixel change in the hand slot crop
    tapped: bool
    slot_emptied: bool = False     # the slot showed the empty placeholder during the settle window
    card_px: Optional[tuple[int, int]] = None
    tile_px: Optional[tuple[int, int]] = None

    @property
    def elixir_dropped(self) -> bool:
        # Every card costs >= 1. In `settle_s` (default 1.0 s) regen adds at most ~0.7 (double elixir),
        # so a real spend shows as a drop of at least ~0.3; at 10 nothing regenerates at all.
        return self.elixir_after is not None and self.elixir_after <= self.elixir_before - 0.25

    @property
    def ok(self) -> bool:
        return self.tapped and (self.slot_emptied or self.elixir_dropped)


@dataclass
class SmokeResult:
    ok: bool
    reason: str
    plays: list[PlayCheck] = field(default_factory=list)


slot_crop = HudReader.slot_crop


def write_ppm(path: Path, img: np.ndarray) -> None:
    """Binary PPM (opens in Preview / any viewer); avoids an image library dependency."""
    h, w = img.shape[:2]
    with open(path, "wb") as f:
        f.write(f"P6 {w} {h} 255\n".encode())
        f.write(np.ascontiguousarray(img[..., :3], dtype=np.uint8).tobytes())


def run_smoke(frames, ctl, reader: HudReader, *, plays: int = 3, slot: int = 0,
              at: tuple[float, float] = DEFAULT_AT, min_elixir: float = 9.0, dry_run: bool = False,
              start_timeout_s: float = 300.0, play_timeout_s: float = 60.0, settle_s: float = 1.0,
              out_of_match_s: float = 3.0, poll_s: float = 0.1,
              now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
              log: Callable[[str], None] = print, out_dir: Optional[Path] = None) -> SmokeResult:
    """``frames`` has ``latest()`` -> frame with ``.image`` (RGB) or None; ``ctl`` has ``play(slot, nx, ny)``
    and ``profile.hand_slots``. Validates the board point and slot before waiting for anything."""
    if not 0 <= slot < len(ctl.profile.hand_slots):
        raise ValueError(f"hand slot {slot} does not exist")
    ctl.board_to_frame(*at)                                     # raises if off the board

    def read() -> tuple[Optional[object], Optional[HudRead]]:
        f = frames.latest()
        return (f, None) if f is None else (f, reader.read(f.image))

    log(f"waiting for a match (up to {start_timeout_s:.0f} s): start Training Camp on the phone")
    t0 = now()
    while True:
        f, r = read()
        if r is not None and r.in_match:
            break
        if now() - t0 > start_timeout_s:
            return SmokeResult(False, "no match seen")
        sleep(poll_s)
    log(f"match detected (elixir {r.elixir:.1f})")

    done: list[PlayCheck] = []
    for i in range(plays):
        t1, out_since = now(), None
        while True:
            f, r = read()
            if r is None or not r.in_match:
                out_since = out_since if out_since is not None else now()
                if now() - out_since > out_of_match_s:
                    return SmokeResult(False, "match HUD gone (match over or a menu opened)", done)
            else:
                out_since = None
                # never tap an empty slot: the game answers "No card selected" (seen 2026-12-20)
                if r.elixir >= min_elixir and not reader.slot_empty(f.image, ctl.profile.hand_slots[slot]):
                    break
            if now() - t1 > play_timeout_s:
                return SmokeResult(False, f"elixir never reached {min_elixir}", done)
            sleep(poll_s)

        e0, before = r.elixir, f.image
        crop0 = slot_crop(before, ctl.profile.hand_slots[slot]).astype(np.int16)
        card_px = tile_px = None
        if not dry_run:
            card_px, tile_px = ctl.play(slot, *at)
        # watch the whole settle window: the emptied slot lasts only about a second
        emptied, t_play = False, now()
        fa, ra = f, r
        while now() - t_play < settle_s:
            sleep(poll_s)
            g, rg = read()
            if g is not None:
                fa, ra = g, rg
                emptied = emptied or reader.slot_empty(g.image, ctl.profile.hand_slots[slot])
        after = fa.image if fa is not None else before
        e1 = ra.elixir if ra is not None and ra.in_match else None
        change = float(np.abs(slot_crop(after, ctl.profile.hand_slots[slot]).astype(np.int16) - crop0).mean())
        pc = PlayCheck(i, e0, e1, change, not dry_run, emptied, card_px, tile_px)
        done.append(pc)
        e1s = "n/a" if e1 is None else f"{e1:.2f}"
        verdict = "dry run" if dry_run else ("OK" if pc.ok else "NOT CONFIRMED")
        log(f"play {i}: slot {slot} -> card px {card_px}, tile px {tile_px}; elixir {e0:.2f} -> {e1s}, "
            f"slot emptied {emptied}, card change {change:.1f}  [{verdict}]")
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            write_ppm(out_dir / f"play{i}_before.ppm", before)
            write_ppm(out_dir / f"play{i}_after.ppm", after)

    if dry_run:
        return SmokeResult(True, "dry run: HUD read, nothing tapped", done)
    bad = [p.index for p in done if not p.ok]
    return SmokeResult(not bad, "all plays confirmed" if not bad else f"plays not confirmed: {bad}", done)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="mi9se_1080x2340")
    ap.add_argument("--deck", default="icebow", help="only for clashrl.BoardWarp's src dir")
    ap.add_argument("--plays", type=int, default=3)
    ap.add_argument("--slot", type=int, default=0, help="hand slot 0-3, left to right")
    ap.add_argument("--at", default=f"{DEFAULT_AT[0]},{DEFAULT_AT[1]:.4f}", help="board point nx,ny (me at bottom)")
    ap.add_argument("--min-elixir", type=float, default=9.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait", type=float, default=300.0, help="seconds to wait for a match to start")
    ap.add_argument("--out", type=Path, default=None, help="save before/after frames (PPM) here")
    a = ap.parse_args(argv)
    nx, ny = (float(v) for v in a.at.split(","))

    from .. import obs_contract as OC
    from .capture import FrameSource
    from .control import Controller, device_warp, load_device
    from .scrcpy_link import ScrcpyLink

    profile = load_device(a.device)
    warp = device_warp(profile, OC.load_deck(a.deck))
    reader = HudReader(profile.raw["hud"])
    with ScrcpyLink(max_size=1280, control=not a.dry_run) as link:
        src = FrameSource(link).start()
        try:
            if src.wait_newer(0, timeout=10) is None:
                print("no frame from the phone within 10 s")
                return 2
            ctl = Controller(link.send, lambda: src.stream_size, profile, warp)
            res = run_smoke(src, ctl, reader, plays=a.plays, slot=a.slot, at=(nx, ny),
                            min_elixir=a.min_elixir, dry_run=a.dry_run, start_timeout_s=a.wait,
                            out_dir=a.out)
        finally:
            src.stop()
    print(f"{'PASS' if res.ok else 'FAIL'}: {res.reason}")
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
