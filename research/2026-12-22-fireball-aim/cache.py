"""Raw reads (before the lead) nearest each logged decision of auto24-26, one pickle per match; reuses
2026-12-22-auto25-regression/cache_reads.py. usage: cache.py OUT_DIR [workers]"""
import sys
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-22-auto25-regression"))
import cache_reads as cr

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    jobs = sorted(cr.matches(24) + cr.matches(25) + cr.matches(26), key=lambda m: -len(m[2]))
    with get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 3, cr.init) as pool:
        for m in pool.imap_unordered(cr.work, [(j, str(out)) for j in jobs]):
            print(m, flush=True)
