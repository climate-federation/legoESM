"""Campaign diagnostic (not for the branch): records of the instrumented replay of one failing step.

``record(tag, arrays)`` is the jax.debug.callback target (ordered); ``flush`` writes, per rank, a text summary
(per record: non-finite counts per array) and an npz holding the bad columns of every array of every record."""
import os
import numpy as np

_recs = []


def record(tag, arrays):
    _recs.append((tag, {k: np.asarray(v) for k, v in arrays.items()}))


def _model_order(tag):
    """The stage callbacks are emitted after the physics ones; model order is input, dynamics, physics, rest."""
    return {"STAGE 0_in": 0, "STAGE 1_postdyn": 1}.get(tag, 2 if not tag.startswith("STAGE") else 3)


def flush(out_dir, rank, extra):
    lines, cols, first = [], [], None
    _recs.sort(key=lambda r: _model_order(r[0]))   # stable
    owned = np.asarray(extra["owned"], bool)
    ncell = owned.shape[0]
    badrow = np.zeros(ncell, bool)   # union over every record, so a later failure elsewhere is saved too
    for _, a in _recs:
        for v in a.values():
            if v.dtype.kind == "f" and v.ndim >= 1 and v.shape[0] == ncell:
                badrow |= ~np.isfinite(v.reshape(ncell, -1)).all(1)
    cols = (np.nonzero(badrow & owned)[0].tolist() + np.nonzero(badrow & ~owned)[0].tolist())[:12]   # owned cells first
    for i, (tag, a) in enumerate(_recs):
        bad = {k: int((~np.isfinite(v)).sum()) for k, v in a.items() if v.dtype.kind == "f"}
        bad = {k: n for k, n in bad.items() if n}
        lines.append("rec %03d %-46s non-finite: %s" % (i, tag, bad or "none"))
        neg = {k: (int((v < 0).sum()), float(np.nanmin(v))) for k, v in a.items()
               if v.dtype.kind == "f" and v.ndim == 2 and (k.startswith("in_") or tag.startswith("STAGE")) and k not in ("T", "in_T")}
        neg = {k: "%d cells, min %.2e" % t for k, t in neg.items() if t[0]}
        if tag.startswith("STAGE") or "convection" in tag or "tofd" in tag or "microphysics" in tag:
            lines.append("      negatives (%d cells x levels on this rank): %s" % (next(iter(a.values())).size if a else 0, neg or "none"))
        if first is None:
            for k, v in a.items():
                if v.dtype.kind == "f" and not np.isfinite(v).all():   # any dimension: surface pressure counts too
                    first = (k, i, tag)
                    where = ""
                    if v.ndim == 2 and v.shape[0] == ncell:
                        c = np.nonzero((~np.isfinite(v)).any(1))[0]
                        where = "; columns %s (%d owned), levels of the first %s" % (
                            c[:6].tolist(), int(owned[c].sum()), np.nonzero(~np.isfinite(v[c[0]]))[0].tolist())
                    lines.append("   first non-finite array in model order: %s in record %d (%s)%s" % (k, i, tag, where))
                    break
    save = {"cols": np.asarray(cols), "tags": np.asarray([t for t, _ in _recs])}
    for k, v in extra.items():
        save["host_" + k] = np.asarray(v)
    for i, (tag, a) in enumerate(_recs):
        for k, v in a.items():
            if cols and v.ndim >= 1 and v.shape[0] == ncell:
                save["r%03d_%s" % (i, k)] = v[cols]
            elif v.size <= 64:
                save["r%03d_%s" % (i, k)] = v
    with open(os.path.join(out_dir, "nf_replay_rank%d.txt" % rank), "w") as f:
        f.write("\n".join(lines) + "\n")
    np.savez(os.path.join(out_dir, "nf_replay_rank%d.npz" % rank), **save)
    _recs.clear()
