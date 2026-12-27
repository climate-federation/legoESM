"""Bank compiled vert_smooth and turbdiff smoothing calls on fixed inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from oracle import DIFF, Oracle
from run_oracle import _finite

HERE = Path(__file__).resolve().parent


def bank_smoothing(lib, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    oracle = Oracle(lib)
    # Nonuniform mass, signed tendencies, inactive columns and untouched endpoints.
    tendency = (np.arange(30, dtype=np.float64).reshape(5, 6) - 13.0) ** 3
    mass = np.broadcast_to(2.0 ** np.arange(6), tendency.shape)
    mask = np.array([1.0, 0.0, 0.5, 1.0, 0.0])
    inputs = dict(cur_tend=tendency, disc_mom=mass, smotfac=mask)
    cases = (
        ("half_mask", 1, 6, 0.2, 1, 1),
        ("full_no_optionals", 0, 6, 0.25, 0, -1),
        ("implicit_mask", 1, 6, 0.2, 1, -1),
        ("disabled_mask", 1, 6, 0.2, 1, 0),
        ("two_interior", 1, 4, 0.2, 0, 1),
        ("single_interior", 1, 3, 0.2, 0, 0),
    )
    calls = []
    for name, k_tp, k_sf, factor, has_mask, use_mask in cases:
        i_st, i_en = 2, 4
        output = oracle.vert_smooth(inputs, i_st, i_en, k_tp, k_sf, factor, has_mask, use_mask)
        file = f"{name}.npz"
        np.savez(outdir / file, **{"in_" + k: v for k, v in inputs.items()},
                 out_cur_tend=output["cur_tend"])
        calls.append(dict(file=file, i_st=i_st, i_en=i_en, k_tp=k_tp, k_sf=k_sf,
                          factor=factor, has_mask=has_mask, use_mask=use_mask))
    (outdir / "vert_smooth.json").write_text(json.dumps(calls, indent=1) + "\n")

    baseline = HERE / "banked" / "calls"
    manifest = json.loads((baseline / "calls.json").read_text())
    for mode in (1, 2):
        path = outdir / f"mode{mode}" / "calls"
        path.mkdir(parents=True, exist_ok=True)
        calls = []
        for name, source in (("init", "01_turbdiff.npz"), ("step", "02_turbdiff.npz"),
                             *([("zero_mask", "02_turbdiff.npz")] if mode == 2 else [])):
            meta = next(c for c in manifest["calls"] if c["file"] == source)
            with np.load(baseline / source) as ref:
                inputs = {k: ref[f"in_{k}"] for k, _ in DIFF}
            # Exercise the geographic ramp as well as the two endpoints.
            inputs["trop_mask"] = inputs["trop_mask"].copy()
            inputs["trop_mask"][0] = 0.5
            if name == "zero_mask":
                inputs["trop_mask"][:] = 0.0
            nvec, ke = inputs["t"].shape
            oracle.setup(ke, manifest["k1500m"])
            cfg = oracle.forcing_smoothing(0.2, mode)
            out = oracle.turbdiff(inputs, 1, nvec, meta["linit"], meta["ltkeinp"],
                                  meta["lrunsso"], meta["lruncnv"], meta["dt"])
            file = f"{name}.npz"
            np.savez(path / file, **{"in_" + k: v for k, v in inputs.items()},
                     **{"out_" + k: v for k, v in out.items() if isinstance(v, np.ndarray)})
            with np.load(path / file) as data:
                if not _finite(data, meta["linit"], {k for k, kind in DIFF if kind == "out"}):
                    raise RuntimeError(f"non-finite oracle results in mode {mode}, {name}")
            calls.append(dict(meta, file=file, ldoexpcor=out["ldoexpcor"],
                              ldocirflx=out["ldocirflx"]))
        (path / "calls.json").write_text(json.dumps(dict(manifest, cfg=cfg, calls=calls),
                                                   indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bank_smoothing(args.lib, args.out)
