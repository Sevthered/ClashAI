"""Measure the live link without touching the game.

    python -m pipeline.live.probe [--max-size 1280] [--trials 5]

Prints the stream size, frame rate over 3 s, decode time, and inject-to-visible latency: the time from
sending EXPAND_NOTIFICATION_PANEL on the control socket until a decoded frame shows the top third of the
screen changed. The shade is system UI, so this never taps the game; it includes the shade's own
slide-in start, so it is an upper bound on the tap path. A static screen sends few frames, so run it
on something animated (the game's home screen) for a meaningful frame rate.

Reference, Mi 9 SE over USB 2, 2026-12-20: max_size 1280 -> 590x1280, 60 fps, decode 3.7 ms median,
inject-to-visible 171 ms median (152-184 ms); taps on the game's nav tabs 128-225 ms.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .capture import FrameSource
from .scrcpy_link import MSG_COLLAPSE_PANELS, MSG_EXPAND_NOTIFICATION_PANEL, ScrcpyLink


def _changed(frame, base, thresh: float) -> bool:
    top = slice(0, base.shape[0] // 3)
    return float(np.abs(frame.image[top].astype(np.int16) - base[top]).mean()) > thresh


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--max-size", type=int, default=1280)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=12.0, help="mean abs gray change in the top third")
    a = ap.parse_args(argv)

    with ScrcpyLink(max_size=a.max_size) as link:
        src = FrameSource(link, pixel_format="gray").start()
        first = src.wait_newer(0, timeout=10)
        if first is None:
            print("no frame within 10 s")
            return 1
        print(f"device={link.device_name} stream={src.stream_size}")
        n0 = src.latest().index
        time.sleep(3)
        last = src.latest()
        print(f"frames over 3 s: {(last.index - n0) / 3:.1f}/s, last decode {last.decode_ms:.1f} ms")

        lat = []
        for i in range(a.trials):
            time.sleep(1.0)
            base_f = src.latest()
            base = base_f.image.astype(np.int16)
            t0 = time.perf_counter()
            link.send(bytes([MSG_EXPAND_NOTIFICATION_PANEL]))
            seen, idx = None, base_f.index
            while time.perf_counter() - t0 < 3 and seen is None:
                f = src.wait_newer(idx, timeout=0.5)
                if f is None:
                    continue
                idx = f.index
                if _changed(f, base, a.threshold):
                    seen = f.t_host - t0
            link.send(bytes([MSG_COLLAPSE_PANELS]))
            lat.append(seen)
            print(f"trial {i}: {'%.0f ms' % (seen * 1000) if seen is not None else 'no change in 3 s'}")
            time.sleep(1.5)
        src.stop()
        ok = [x for x in lat if x is not None]
        if ok:
            print(f"inject-to-visible median {np.median(ok) * 1000:.0f} ms "
                  f"(min {min(ok) * 1000:.0f}, max {max(ok) * 1000:.0f}, {len(ok)}/{len(lat)} seen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
