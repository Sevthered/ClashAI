"""Record frames from the phone, never tap: raw material for checking the screen readers offline.

    python -m pipeline.live.record --out /tmp/frames --seconds 240 --every 0.5

Saves ``frame_<n>_<ms>.png`` (RGB stream frames, PNG via Pillow; not OpenCV, whose bundled FFmpeg clashes
with PyAV's in one process on macOS) at most every ``--every`` seconds,
only when a newer frame arrived (scrcpy sends frames only on screen change). Opens the scrcpy link
without a control socket, so nothing it does can reach the game.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=240.0)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--max-size", type=int, default=1280)
    a = ap.parse_args(argv)

    from PIL import Image

    from .capture import FrameSource
    from .scrcpy_link import ScrcpyLink

    a.out.mkdir(parents=True, exist_ok=True)
    n, last = 0, -1
    with ScrcpyLink(max_size=a.max_size, control=False) as link:
        src = FrameSource(link).start()
        try:
            if src.wait_newer(0, timeout=10) is None:
                print("no frame from the phone within 10 s")
                return 2
            t0 = time.monotonic()
            while time.monotonic() - t0 < a.seconds:
                fr = src.wait_newer(last, timeout=a.every * 4)
                if fr is not None and fr.index != last:
                    last = fr.index
                    ms = int((time.monotonic() - t0) * 1000)
                    Image.fromarray(fr.image).save(a.out / f"frame_{n:05d}_{ms:07d}.png")
                    n += 1
                time.sleep(a.every)
        finally:
            src.stop()
    print(f"{n} frames -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
