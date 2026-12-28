"""Control C3 closed: the error of "nothing changes" recomputed with plain numpy from the fields the GPU run saved (its own wet cells),
against the CPU run (6 of 39873 ocean cells differ). Also the model's own day-6 error, against mae.json."""
import glob, json
import numpy as np
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
row = lambda p: {r["date"]: r["mae"] for r in json.load(open(p))["rows"]}
cpu, gpu = row(f"{P}/persist/mae.json"), row(f"{P}/model_oldparams/mae.json"); worst = {"nothing changes": 0., "model": 0.}
for f in sorted(glob.glob(f"{P}/model_oldparams_s8/fields_*.npz")):
    q = {k: v.astype(np.float64) for k, v in np.load(f).items()}; d = f[-14:-4]
    for m, tag, ref in (("nothing changes", "start", cpu), ("model", "model6", gpu)):
        out = {}
        for k in ("T", "S", "u", "v", "eta"):
            w = q[f"w_{k}"]; a, o = (np.where(w > 0, q[f"{t}_{k}"], 0.) for t in (tag, "oras6"))
            if k == "eta": a, o = a - (w * a).sum() / w.sum(), o - (w * o).sum() / w.sum()
            out[k] = (w * np.abs(a - o)).sum() / w.sum()
        rel = {k: out[k] / ref[d][5][k] - 1 for k in out}; worst[m] = max(worst[m], *map(abs, rel.values()))
        print(d, "day 6", m, {k: f"{100 * v:+.3f} %" for k, v in rel.items()})
print("C3b largest difference:", {k: f"{100 * v:.3f} %" for k, v in worst.items()}, "PASS" if worst["nothing changes"] < 0.01 and worst["model"] < 1e-5 else "FAIL"); print("C3_DONE")
