"""Verify a rebuilt ORAS5 L75 day store before training uses it.

Checks (each prints PASS/FAIL with its count; exit 1 on any FAIL):
  * every day 1993-01-01..2022-12-31 has a valid day file, and every month a DONE marker;
  * meta.json carries the conservative remap id and build provenance (git sha, clean tree);
  * the T/S NaN mask (land) is identical on every day;
  * on N days spread over the record, every cell finite in the OLD store is finite in the new.

    python verify_oras5_store.py NEW_STORE --old OLD_STORE [--n-sample 24]
        [--first 1993-01-01 --last 2022-12-31]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from legoesm.training import oras5_ocean as O

NTS = 2 * O.NLEV                                  # thetao, so channels


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("store", type=Path)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--n-sample", type=int, default=24)
    p.add_argument("--first", default="1993-01-01")
    p.add_argument("--last", default="2022-12-31")
    a = p.parse_args(argv)
    if a.n_sample < 2 or a.old.resolve() == a.store.resolve():
        raise SystemExit("need --n-sample >= 2 and an --old store other than the one verified")
    fails = []

    def report(name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
        if not ok:
            fails.append(name)

    days = np.arange(np.datetime64(a.first, "D"), np.datetime64(a.last, "D") + 1)
    if days.size < a.n_sample:
        raise SystemExit(f"--first..--last holds {days.size} days, fewer than --n-sample")
    meta = O.read_meta(a.store)
    bb = meta.get("built_by", {})
    report("meta", meta.get("remap") == O.REMAP and bool(bb.get("git_sha")) and bb.get("git_dirty") is False,
           f"remap {meta.get('remap')!r}, built_by {bb}")
    O.check_grid(a.store, np.arange(-89.5, 90.0), np.arange(360.0))
    want = {f"{m}.DONE" for m in np.unique(days.astype("datetime64[M]")).astype(str)}
    have = {f.name for f in (a.store / "done").glob("*.DONE")}
    report("done markers", want <= have, f"{len(have & want)} of {len(want)}; missing "
           f"{sorted(want - have)[:3]}; outside the range {len(have - want)}")

    mask0, bad, mask_diff = None, [], []
    for d in days:
        try:
            x = O.load_day(a.store, d)
        except (OSError, ValueError) as e:
            bad.append(f"{d} {e}")
            continue
        if x.dtype != np.float32:
            bad.append(f"{d} dtype {x.dtype}")
            continue
        m = np.isfinite(x[:NTS])
        if mask0 is None:
            mask0 = m
        elif not np.array_equal(m, mask0):
            mask_diff.append(f"{d} ({int((m != mask0).sum())} cells)")
    report("day files", not bad, f"{days.size - len(bad)} of {days.size} valid" + (f"; first bad {bad[:3]}" if bad else ""))
    report("T/S land mask fixed", not mask_diff,
           f"{len(mask_diff)} days differ from day 0" + (f"; first {mask_diff[:3]}" if mask_diff else "")
           + f"; wet T/S cells {int(mask0.sum()) if mask0 is not None else 0}")

    lost, dmean = [], []
    cosw = np.cos(np.deg2rad(np.arange(-89.5, 90.0)))[:, None] * np.ones((1, O.NLON))
    for d in days[np.linspace(0, days.size - 1, a.n_sample).astype(int)]:
        old, new = O.load_day(a.old, d), O.load_day(a.store, d)
        n = int((np.isfinite(old) & ~np.isfinite(new)).sum())
        if n:
            lost.append(f"{d}: {n}")
        both = np.isfinite(old[0]) & np.isfinite(new[0])          # surface T, common wet cells
        dmean.append(float(np.sum(cosw * (new[0] - old[0]), where=both) / np.sum(cosw, where=both)))
    report("no lost ocean vs old store", not lost,
           f"{a.n_sample} sampled days" + (f"; {lost[:3]}" if lost else ""))
    # values: the remap moves each value by an eighth of a degree, so the area-mean surface T over
    # the cells both stores cover must stay put (a wrong or garbage remap moves it by kelvins)
    dm = np.abs(np.asarray(dmean))
    report("surface-T area mean vs old store", bool(np.isfinite(dm).all() and dm.max() < 0.05),
           f"max |new - old| {dm.max():.4f} K over {a.n_sample} days, non-finite {int((~np.isfinite(dm)).sum())}")
    print("VERIFY_DONE " + ("FAIL " + ",".join(fails) if fails else "ALL PASS"), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
