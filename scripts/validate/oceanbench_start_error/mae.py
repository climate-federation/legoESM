"""Error per variable and lead day on the 32 held-out dates, through the unchanged scorer of the trainings.

MODE=persist: the model step changes nothing, so the start state is the forecast of every day.
MODE=model:   the model itself.
Also the terms of the training's own score (10 days, 4 members), whole and per variable: in persist, and in model with STRIDE > 1 (every STRIDE-th date).
"""
import json, os, sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp
sys.path.insert(0, os.environ["REPO"] + "/scripts/run")
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

MODE = os.environ["MODE"]; assert MODE in ("persist", "model"), MODE
STRIDE = int(os.environ.get("STRIDE", 1))
FINITE = T.state_finiteness
if MODE == "persist":
    T.make_step = lambda model, dt: (lambda s, cfg, fw=None, sf=None: s)

ENERGY = O.energy_loss


def energy_by_field(members, target, w, std, demean_eta=True):
    """[the scorer's own value, then the value if only T, only S, only u, only v, only sea level counted]"""
    f = lambda sd: ENERGY(members, target, w, sd, demean_eta)
    return jnp.stack([f(std)] + [f({q: std[q] if q == k else 1e30 for q in O.FIELDS}) for k in O.FIELDS])


O.energy_loss = energy_by_field


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    rows = []
    for j, (d, x) in enumerate(zip(dates, samples)):
        if j % STRIDE: continue
        T.state_finiteness = O.state_fields            # read when the function is traced: the scorer then returns each day's fields
        loss, f = deterministic(params, x)
        day = lambda t, i: {k: t[k][i] for k in O.FIELDS}
        row = dict(date=str(d), loss=np.asarray(loss).tolist(),
                   mae=[{k: float(v) for k, v in O.field_mae(day(f, i), day(x["tgt"], i), day(x["w"], i)).items()} for i in range(len(loss))])
        still = all(np.array_equal(np.asarray(f[k][i]), np.asarray(x["ic"][k]), equal_nan=True) for k in O.FIELDS for i in range(len(loss)))
        assert still == (MODE == "persist"), (MODE, still)   # persist: every day is the start state, bit for bit; model: it is not
        row["weight_sums"] = [{k: float(np.sum(np.asarray(x["w"][k][i]))) for k in O.FIELDS} for i in range(len(loss))]
        if STRIDE > 1:                                 # fields of days 1, 3, 6 for looking at where the error sits
            pack = {f"model{i + 1}_{k}": f[k][i] for i in (0, 2, 5) for k in O.FIELDS} | {f"oras{i + 1}_{k}": x["tgt"][k][i] for i in (0, 2, 5) for k in O.FIELDS} \
                | {f"start_{k}": x["ic"][k] for k in O.FIELDS} | {f"w_{k}": x["w"][k][5] for k in O.FIELDS}
            np.savez(Path(out) / f"fields_{d}.npz", **{q: np.asarray(v, np.float32) for q, v in pack.items()})
        if MODE == "persist" or STRIDE > 1:            # the 10-day, 4-member score is dear with the real model
            T.state_finiteness = FINITE
            row["terms"] = {k: np.asarray(v).tolist() for k, v in statistical(params, build_stat(j, d))[0].items()}
        rows.append(row); print(MODE, d, np.round(row["loss"], 5), row.get("terms"), flush=True)
        (Path(out) / "mae.json").write_text(json.dumps(dict(mode=MODE, protocol=protocol, rows=rows), default=str))
    print("MAE_DONE", MODE, len(rows), flush=True)


T.energy_evaluate = evaluate
T.main(sys.argv[1:])
