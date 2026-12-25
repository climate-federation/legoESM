"""Daily ORAS5 (75 levels, 1 degree) -> lat-lon C-grid ocean fields + the ocean-WB loss.

Store: ``scripts/data/download_oras5_cmems_l75.py`` -- one float32 ``(304, 180, 360)`` ``.npy``
per day on the model's tracer grid (lat -89.5..89.5 S->N, lon 0..359), channels thetao, so, uo,
vo at 75 levels then zos, mlotst, siconc, sithick, NaN on land, ``meta.json`` alongside.

Vertical: ORAS5 level k IS model level k (ORAS5 depths equal eORCA1 L75 ``gdept_1d`` to 2e-4 m;
the model runs on eORCA1 ``e3t_1d`` and puts its centres at layer midpoints, <= 0.65 m away).
``check_levels`` refuses a model whose centres sit further than ``LEVEL_TOL_M`` from the store's.

Horizontal: T/S/eta at centres as stored; u, v averaged to C-grid faces (u: seam face from the
two edge columns; v: polar faces carry no target).  Wet model cells with no ORAS5 value are
filled by neighbour averaging and MASKED out of the loss; the initial T, S instead come from
``place_ts`` (the OMIP driver's observed-profile placement).

Loss (Neptune-style L1, as the phase-1 probe): per variable, sum over valid cells of
|pred - target| x area x layer thickness / summed weights / that variable's weighted std
(one fixed std per variable, pooled over the training samples' initial days);
T, S, u, v, eta averaged with equal weight; eta with its area-weighted mean removed on both sides.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

NLEV, NLAT, NLON = 75, 180, 360
LEVEL_TOL_M = 1.0
# The store builder's horizontal remap; ``check_grid`` refuses any other (the earlier S2S block
# remap sat 0.125 deg west and south of the centres it was stored at).
REMAP = "legoesm.grids.regridding.conservative_regrid_latlon onto lat -89.5..89.5, lon 0..359"
FIELDS = ("T", "S", "u", "v", "eta")


def read_meta(store) -> dict:
    return json.loads((Path(store) / "meta.json").read_text())


def check_levels(store, z_full_m) -> None:
    d = np.asarray(read_meta(store)["depths_m"])
    z = np.abs(np.asarray(z_full_m, np.float64))
    if z.shape != d.shape or np.abs(z - d).max() > LEVEL_TOL_M:
        raise ValueError(f"model level centres differ from the ORAS5 store's by more than "
                         f"{LEVEL_TOL_M} m (max {np.abs(z - d).max() if z.shape == d.shape else 'n/a'};"
                         f" model {z.shape}, store {d.shape})")


def check_grid(store, lat_c_deg, lon_c_deg) -> None:
    """Refuse a store not remapped conservatively onto exactly these model cell centres."""
    m = read_meta(store)
    if m.get("remap") != REMAP:
        raise ValueError(f"ORAS5 store {store} was remapped with {m.get('remap')!r}, not the "
                         f"conservative remap onto the model centres; rebuild it")
    for name, have, want in (("lat", m["lat_centres"], lat_c_deg), ("lon", m["lon_centres"], lon_c_deg)):
        have, want = np.asarray(have, np.float64), np.asarray(want, np.float64)
        if have.shape != want.shape or not np.allclose(have, want, rtol=0.0, atol=1e-6):
            raise ValueError(f"ORAS5 store {name} centres differ from the model's")


def check_climatology(clim_dir, store) -> None:
    """Refuse climatologies not built from a store with the conservative remap, or built with a
    remap other than the training store's."""
    m = json.loads((Path(clim_dir) / "meta.json").read_text())
    if m.get("oras5_remap") != REMAP or read_meta(store).get("remap") != REMAP:
        raise ValueError(f"climatologies in {clim_dir} come from an ORAS5 store remapped with "
                         f"{m.get('oras5_remap')!r}, not the conservative remap onto the model "
                         f"centres; rebuild them from the new store")


def load_day(store, date) -> np.ndarray:
    """One stored day, ``(304, 180, 360)`` float32 (memory-mapped)."""
    a = np.load(Path(store) / f"{np.datetime64(date, 'D')}.npy", mmap_mode="r")
    if a.shape != (4 * NLEV + 4, NLAT, NLON):
        raise ValueError(f"{date}: bad ORAS5 day shape {a.shape}")
    return a


def _fill(f, valid, wet2, n_iter=200):
    """Fill wet cells lacking data by repeated 4-neighbour averaging of valid values."""
    f = np.where(valid, f, 0.0)
    v = valid.astype(float)
    for _ in range(n_iter):
        need = (v == 0) & wet2
        if not need.any():
            break
        s = sum(np.roll(np.where(v > 0, f, 0), sh, ax) for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)))
        n = sum(np.roll(v, sh, ax) for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)))
        upd = need & (n > 0)
        f = np.where(upd, s / np.maximum(n, 1), f)
        v = np.where(upd, 1.0, v)
    left = (v == 0) & wet2
    if left.any():
        f = np.where(left, f[v > 0].mean(), f)
    return f


def depth_cap(days, dz):
    """ORAS5's own column depth on the model grid: bottom interface of the deepest level
    with finite T reached from the surface without a gap; 0 = land.  ``days`` are stored
    days whose T masks must agree (ORAS5 land is time-invariant).  Returns
    ``(cap (lat, lon), n_columns_with_valid_cells_below_a_gap)``."""
    valid = [np.isfinite(np.asarray(d[:NLEV])) for d in days]
    for k, v in enumerate(valid[1:], 1):
        if not np.array_equal(v, valid[0]):
            raise ValueError(f"ORAS5 T mask differs between stored day 0 and day {k}")
    lead = np.cumprod(valid[0], axis=0).sum(axis=0)
    z_bot = np.concatenate([[0.0], np.cumsum(np.asarray(dz, np.float64))])
    return z_bot[lead], int((valid[0].sum(axis=0) > lead).sum())


def face_walls(wet, lat, lon):
    """Open-level counts at the 1-degree model faces from a finer ocean mask.

    ``wet`` (lev, lat, lon) is the native mask (e.g. 0.25-degree ORAS5, finite T),
    whose points include the 1-degree cell edges.  A face is open at a level when
    a native point ON its edge, strictly inside its span, is wet there; the count
    runs from the surface down to the first closed level.  Returns
    ``face_nlev_u`` (NLAT, NLON+1) and ``face_nlev_v`` (NLAT+1, NLON) in the
    model's face layout (u-face c between cells c-1 and c, periodic)."""
    lon = np.asarray(lon) % 360.0
    o = np.argsort(lon)
    lon, wet, lat = lon[o], np.asarray(wet, bool)[:, :, o], np.asarray(lat)
    lead = lambda x: np.cumprod(x, axis=0).sum(axis=0)
    def col(x):
        k = np.flatnonzero(np.isclose(lon, x % 360.0))
        if k.size != 1:
            raise ValueError(f"native mask has no single column on edge lon {x}")
        return wet[:, :, k[0]]
    def row(y):
        k = np.flatnonzero(np.isclose(lat, y))
        return wet[:, k[0], :] if k.size == 1 else None
    nlu = np.zeros((NLAT, NLON), int)                 # face east of cell i
    for i in range(NLON):
        c = col(i + 0.5)
        for j in range(NLAT):
            r = (lat > -90.0 + j) & (lat < -89.0 + j)
            nlu[j, i] = lead(c[:, r].any(axis=1)) if r.any() else 0
    nlv = np.zeros((NLAT + 1, NLON), int)
    for j in range(1, NLAT):
        r = row(-90.0 + j)
        if r is None:
            continue
        for i in range(NLON):
            c = ((lon > i - 0.5) & (lon < i + 0.5)) if i else ((lon > 359.5) | (lon < 0.5))
            nlv[j, i] = lead(r[:, c].any(axis=1))
    return np.concatenate([nlu[:, -1:], nlu], axis=1), nlv


def close_false_openings(wet, lat, lon, face_nlev_u, face_nlev_v, cell_nlev):
    """Close model faces that join waters the native mask separates INSIDE the cell.

    :func:`face_walls` looks at the cell edges only, so a cell crossed by land (a
    peninsula or island chain) can be open on both sides of it.  Two open sides of a
    cell belong together when native wet points inside the cell connect them (5 x 5
    points, 4 neighbours) at any level where both are open.  When the sides fall into
    more than one group, the group with the largest sum of open levels stays open and
    the faces of the others close.  ``cell_nlev`` (NLAT, NLON) is the number of wet
    model levels, 0 on model land; a face towards model land is no opening.  Cells are
    visited in index order on the updated walls.  No water moves: a closed face
    carries none, on either side.

    Returns ``(face_nlev_u, face_nlev_v, closed)``; ``closed`` lists
    ``(kind, row, col, open levels before)``.
    """
    from scipy.ndimage import label
    wet, lat, lon = np.asarray(wet, bool), np.asarray(lat), np.asarray(lon) % 360.0
    n = np.asarray(cell_nlev, int)
    fu, fv, closed = np.array(face_nlev_u, int), np.array(face_nlev_v, int), []
    off = (-0.5, -0.25, 0.0, 0.25, 0.5)
    def rows(j):
        return [np.flatnonzero(np.isclose(lat, -89.5 + j + d)) for d in off]
    cols = [[np.flatnonzero(np.isclose(lon, (i + d) % 360.0)) for d in off] for i in range(NLON)]
    if any(c.size != 1 for q in cols for c in q):
        raise ValueError("native mask longitudes do not hold every quarter-degree point once")
    cols = [np.concatenate(q) for q in cols]
    for j in range(NLAT):
        rj = rows(j)
        if any(r.size != 1 for r in rj) or not n[j].any():
            continue                       # the native grid does not cover this row
        strip = wet[:, np.concatenate(rj)]
        for i in np.flatnonzero(n[j] > 0):
            p = strip[:, :, cols[i]]
            if p[0].all():
                continue
            e = (i + 1) % NLON
            face = {"S": ("v", j, i, n[j - 1, i] if j else 0),
                    "N": ("v", j + 1, i, n[j + 1, i] if j < NLAT - 1 else 0),
                    "W": ("u", j, i, n[j, i - 1]), "E": ("u", j, i + 1, n[j, e])}
            depth = {s: min(int((fu if k == "u" else fv)[a, b]), int(n[j, i]), int(m))
                     for s, (k, a, b, m) in face.items()}
            depth = {s: d for s, d in depth.items() if d > 0}
            if len(depth) < 2:
                continue
            group = {s: s for s in depth}
            for lev in range(sorted(depth.values())[-2]):
                lab = label(p[lev])[0]
                edge = {"S": lab[0, 1:4], "N": lab[-1, 1:4], "W": lab[1:4, 0], "E": lab[1:4, -1]}
                here = [s for s in depth if depth[s] > lev]
                for x, a in enumerate(here):
                    for b in here[x + 1:]:
                        if group[a] != group[b] and set(edge[a][edge[a] > 0]) & set(edge[b][edge[b] > 0]):
                            group = {s: group[a] if g == group[b] else g for s, g in group.items()}
            size = {}
            for s, g in group.items():
                size[g] = size.get(g, 0) + depth[s]
            if len(size) == 1:
                continue
            keep = max(sorted(size), key=size.get)
            for s, g in group.items():
                if g != keep:
                    k, a, b, _ = face[s]
                    closed.append((k, a, b, int((fu if k == "u" else fv)[a, b])))
                    (fu if k == "u" else fv)[a, b] = 0
                    if k == "u" and b in (0, NLON):   # the periodic duplicate column
                        fu[a, 0] = fu[a, NLON] = 0
    return fu, fv, closed


def connected_ocean(wet, face_nlev_u, face_nlev_v):
    """The largest body of wet cells joined through open faces, (NLAT, NLON) bool."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    wet = np.asarray(wet) > 0
    cell = np.arange(wet.size).reshape(wet.shape)
    west = np.roll(cell, 1, axis=1)
    u = (np.asarray(face_nlev_u)[:, :-1] > 0) & wet & np.roll(wet, 1, axis=1)
    v = (np.asarray(face_nlev_v)[1:-1] > 0) & wet[1:] & wet[:-1]
    a, b = np.r_[cell[u], cell[1:][v]], np.r_[west[u], cell[:-1][v]]
    body = connected_components(coo_matrix((np.ones(a.size), (a, b)), (wet.size,) * 2),
                                directed=False)[1].reshape(wet.shape)
    return wet & (body == np.bincount(body[wet]).argmax())


def place_ts(a, meta, grid, z_coord, cell_depths, land_mask):
    """Initial-condition T, S ``(lat, lon, lev)`` placed exactly as the OMIP driver places an
    observed climatology: same-depth nearest-valid fill on the ORAS5 grid, unstable-donor
    rejection, bilinear to the model centres, vertical interpolation to each cell's centroid
    depth; land columns zeroed as the driver does."""
    from legoesm.ocean.init_woa import place_profiles_on_grid
    src = lambda k: np.moveaxis(np.asarray(a[NLEV * k:NLEV * (k + 1)], np.float64), 0, -1)
    T, S = place_profiles_on_grid(src(0), src(1), np.asarray(meta["lat_centres"]),
                                  np.asarray(meta["lon_centres"]), np.asarray(meta["depths_m"]),
                                  grid, z_coord, cell_center_depths=cell_depths)
    m = np.asarray(land_mask)[..., None]
    return np.asarray(T) * m, np.asarray(S) * m


def day_to_fields(a, wet3, u_mask, v_mask):
    """Stored day -> (fields, valid): model layouts T/S (lat,lon,lev), u (lat,lon+1,lev),
    v (lat+1,lon,lev), eta (lat,lon); ``valid`` marks where ORAS5 itself has data."""
    a = np.asarray(a, np.float64)
    wet3 = np.asarray(wet3) > 0
    out, val = {}, {}
    for k, name in enumerate(("T", "S", "u", "v")):
        f = a[NLEV * k:NLEV * (k + 1)]                       # (lev, lat, lon)
        ok = np.isfinite(f)
        lv = []
        for l in range(NLEV):
            if ok[l].any():
                lv.append(_fill(f[l], ok[l], wet3[..., l]))
            elif l == 0:
                raise ValueError(f"ORAS5 {name} has no valid surface cell")
            else:          # no ORAS5 data on this level at all: IC copies the level above (user 2026-11-12)
                lv.append(np.where(wet3[..., l], lv[-1], 0.0))
        f = np.stack(lv, 0)
        out[name] = np.moveaxis(f, 0, -1)
        val[name] = np.moveaxis(ok, 0, -1) & wet3
    zos = a[4 * NLEV]
    val["eta"] = np.isfinite(zos) & wet3[..., 0]
    out["eta"] = _fill(zos, np.isfinite(zos), wet3[..., 0])
    um = np.asarray(u_mask)[..., None] if np.ndim(u_mask) == 2 else np.asarray(u_mask)
    vm = np.asarray(v_mask)[..., None] if np.ndim(v_mask) == 2 else np.asarray(v_mask)
    u, vu = out["u"], val["u"]
    out["u"] = np.concatenate([0.5 * (u[:, -1:] + u[:, :1]), 0.5 * (u[:, :-1] + u[:, 1:]),
                               0.5 * (u[:, -1:] + u[:, :1])], axis=1) * um
    val["u"] = np.concatenate([vu[:, -1:] & vu[:, :1], vu[:, :-1] & vu[:, 1:],
                               vu[:, -1:] & vu[:, :1]], axis=1) & (um > 0)
    v, vv = out["v"], val["v"]
    out["v"] = np.concatenate([v[:1], 0.5 * (v[:-1] + v[1:]), v[-1:]], axis=0) * vm
    val["v"] = np.concatenate([vv[:1] & False, vv[:-1] & vv[1:], vv[-1:] & False], axis=0) & (vm > 0)
    out["eta"] = out["eta"] * wet3[..., 0]
    return out, val


def base_weights(lat_c_deg, h):
    """Area x thickness weights per variable layout (seam u face counted once).

    ``h``: layer thickness [m], ``(nlev,)`` or the model's per-cell ``(lat, lon, nlev)``
    (partial cells, zero below the seabed).  A face takes the THINNER of its two cells
    (NEMO ``e3u_0``/``e3v_0``); polar v faces carry no target, they take their one cell.
    """
    lat_c = np.asarray(lat_c_deg, np.float64)
    nlon = NLON
    h = np.asarray(h, np.float64)
    if h.ndim == 1:
        h = np.broadcast_to(h, (lat_c.size, nlon, h.size))
    area_c = np.cos(np.deg2rad(lat_c))[:, None] * np.ones((1, nlon))
    lat_f = np.concatenate([[lat_c[0] - 0.5 * (lat_c[1] - lat_c[0])],
                            0.5 * (lat_c[:-1] + lat_c[1:]),
                            [lat_c[-1] + 0.5 * (lat_c[-1] - lat_c[-2])]])
    area_v = np.cos(np.deg2rad(lat_f))[:, None] * np.ones((1, nlon))
    area_u = np.cos(np.deg2rad(lat_c))[:, None] * np.ones((1, nlon + 1))
    area_u[:, -1] = 0.0
    hw = np.concatenate([h[:, -1:], h], axis=1)                     # west neighbour of face i
    h_u = np.minimum(hw, np.concatenate([h, h[:, :1]], axis=1))     # (lat, lon+1, lev)
    h_v = np.concatenate([h[:1], np.minimum(h[:-1], h[1:]), h[-1:]], axis=0)
    return {"T": area_c[..., None] * h, "S": area_c[..., None] * h,
            "u": area_u[..., None] * h_u, "v": area_v[..., None] * h_v,
            "eta": area_c * (h[..., 0] > 0)}


def weights(base, valid):
    return {k: jnp.asarray(base[k] * valid[k]) for k in FIELDS}


def field_std(fields_list, w_list):
    """Weighted std per variable pooled over several days (the fixed loss normaliser);
    eta with each day's weighted mean removed first, as :func:`l1_loss` does."""
    out = {}
    for k in FIELDS:
        xs, ws = [], []
        for f, w in zip(fields_list, w_list):
            x, wk = np.asarray(f[k], np.float64), np.asarray(w[k], np.float64)
            if k == "eta":
                x = x - (x * wk).sum() / wk.sum()
            xs.append(x.ravel()); ws.append(wk.ravel())
        x, wk = np.concatenate(xs), np.concatenate(ws)
        mu = (x * wk).sum() / wk.sum()
        out[k] = float(np.sqrt(((x - mu) ** 2 * wk).sum() / wk.sum()))
    return out


def field_mae(pred, target, w):
    """Weighted mean |pred - target| per field in the field's own units (T K, S psu, u/v m/s,
    eta m with each side's weighted mean removed); the weights are :func:`weights`'s."""
    out = {}
    for k in FIELDS:
        p, t, wk = pred[k], target[k], w[k]
        sw = jnp.sum(wk)
        if k == "eta":
            p = p - jnp.sum(wk * p) / sw
            t = t - jnp.sum(wk * t) / sw
        out[k] = jnp.sum(wk * jnp.abs(p - t)) / sw
    return out


def l1_loss(pred, target, w, std):
    """Neptune-style L1; ``pred``/``target`` dicts of FIELDS arrays, ``w`` from :func:`weights`."""
    m = field_mae(pred, target, w)
    return sum(m[k] / std[k] for k in FIELDS) / len(FIELDS)


def _demean_eta(f, wk):
    return f - jnp.sum(wk * f, axis=(-2, -1), keepdims=True) / jnp.sum(wk)


def _ensemble_energy(obs, pair, weight):
    """Weighted mean of the per-vector energy scores (``weight`` over the non-member axes)."""
    from legoesm.ml.loss import energy_score
    return jnp.sum(weight * energy_score(obs, pair)) / jnp.sum(weight)


def energy_loss(members, target, w, std, demean_eta=True):
    """Multivariate energy score of an ensemble, one vector per horizontal column.

    A column's vector is its T, S, u, v profiles and sea level, each divided by ``std``;
    within a field the levels are weighted by ``w`` normalised over the column (so every
    field counts equally, whatever its depth), and the squared distance is the mean over
    FIELDS.  The per-column scores are averaged with the sea-level weight (cos(lat) x wet).
    u and v faces are taken at the tracer column's index (the seam u face and the north v
    face, which have no column, are dropped, as :func:`zonal_power` does).

    ``members``: list of FIELDS dicts (at least two).  ``demean_eta`` False for fields that
    are not sea level itself (e.g. its window variance)."""
    from legoesm.core.profile_metrics import safe_sqrt_nan as safe_sqrt
    ny, nx = target["eta"].shape[:2]

    def prep(f):
        out = {}
        for k in FIELDS:
            x = f[k]
            if k == "eta" and demean_eta:
                x = _demean_eta(x, w[k])
            out[k] = x[:ny, :nx] / std[k]
        return out

    wn = {}
    for k in FIELDS:
        wk = w[k][:ny, :nx]
        if wk.ndim == 3:
            tot = jnp.sum(wk, axis=-1, keepdims=True)
            wn[k] = jnp.where(tot > 0, wk / jnp.where(tot > 0, tot, 1.0), 0.0)
        else:
            wn[k] = (wk > 0).astype(wk.dtype)

    def dist(p, q):
        sq = 0.0
        for k in FIELDS:
            d2 = wn[k] * (p[k] - q[k]) ** 2
            sq = sq + (jnp.sum(d2, axis=-1) if d2.ndim == 3 else d2)
        return safe_sqrt(sq / len(FIELDS))

    ens, t = [prep(m) for m in members], prep(target)
    obs = jnp.stack([dist(e, t) for e in ens])
    pair = jnp.stack([jnp.stack([dist(e1, e2) for e2 in ens]) for e1 in ens])
    return _ensemble_energy(obs, pair, w["eta"][:ny, :nx])


def stats_fields(f, w_eta):
    """Fields entering window statistics: sea level with its weighted mean removed (as the loss)."""
    return dict(f, eta=_demean_eta(f["eta"], w_eta))


def window_stats(s1, s2, n):
    """Window mean and variance per cell from running sums ``s1`` = sum x and ``s2`` = sum x^2
    over ``n`` days (FIELDS dicts).  Variance, not standard deviation: sqrt has an unbounded
    derivative where a field barely varies over the window (deep cells)."""
    mean = {k: s1[k] / n for k in FIELDS}
    return mean, {k: s2[k] / n - mean[k] ** 2 for k in FIELDS}


def _surface(f):
    """Surface level on the 360 tracer columns / 180 rows (u seam face and v north face dropped)."""
    f = f[..., 0] if f.ndim == 3 else f
    return f[:NLAT, :NLON]


def zonal_power(f, w, kmax=60):
    """Zonal power, wavenumbers 1..kmax, of the surface of ``f`` per latitude row, with dry /
    unscored cells zeroed (the same mask on model and ORAS5); row weights cos(lat) x wet fraction
    come from ``w``'s surface."""
    ws = _surface(w)
    x = _surface(f) * (ws > 0)
    return jnp.abs(jnp.fft.rfft(x, axis=-1)[..., 1:kmax + 1]) ** 2 / NLON ** 2, jnp.sum(ws, axis=-1)


SPECTRUM_FLOOR_FRAC = 1e-3   # log floor = this x the target row's mean power: bounds d log p / dp


def spectra_energy_loss(members, target, w, kmax=60):
    """Energy score of the members' zonal log spectra (surface) against the target's, one
    vector per latitude row spanning the wavenumbers and FIELDS (root-mean-square log10 power
    difference); rows weighted by the mean over FIELDS of their cos(lat) x wet-fraction sums."""
    from legoesm.core.profile_metrics import safe_sqrt_nan as safe_sqrt
    sp, tg, rw = [], [], 0.0
    for k in FIELDS:
        pt, rwk = zonal_power(target[k], w[k], kmax)
        # floor from the data only, the same on both sides: without it the log's slope 1/p is
        # unbounded where the model's high-wavenumber power is tiny
        floor = jax.lax.stop_gradient(SPECTRUM_FLOOR_FRAC * jnp.mean(pt, axis=-1, keepdims=True) + 1e-30)
        sp.append(jnp.stack([jnp.log10(zonal_power(m[k], w[k], kmax)[0] + floor) for m in members]))
        tg.append(jnp.log10(pt + floor))
        rw = rw + rwk / len(FIELDS)
    sp, tg = jnp.stack(sp, axis=-1), jnp.stack(tg, axis=-1)   # (members, rows, kmax, fields)
    dist = lambda p, q: safe_sqrt(jnp.mean((p - q) ** 2, axis=(-2, -1)))
    obs = jnp.stack([dist(m, tg) for m in sp])
    pair = jnp.stack([jnp.stack([dist(m1, m2) for m2 in sp]) for m1 in sp])
    return _ensemble_energy(obs, pair, rw)


def curriculum_days(epoch, stages):
    """Rollout length for ``epoch`` from ``stages`` = [(days, epochs), ...] in order."""
    e = 0
    for days, n in stages:
        e += n
        if epoch < e:
            return days
    raise ValueError(f"epoch {epoch} is past the curriculum's {e} epochs")


def state_fields(state):
    return {"T": state.T.data, "S": state.S.data, "u": state.u.data, "v": state.v.data,
            "eta": state.eta.data}


def set_state_fields(state, f):
    return state._replace(T=state.T.replace(data=jnp.asarray(f["T"])),
                          S=state.S.replace(data=jnp.asarray(f["S"])),
                          u=state.u.replace(data=jnp.asarray(f["u"])),
                          v=state.v.replace(data=jnp.asarray(f["v"])),
                          eta=state.eta.replace(data=jnp.asarray(f["eta"])))
