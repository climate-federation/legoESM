"""Make the horizontal flow consistent with a prescribed vertical velocity.

The offline model derives W from the horizontal velocities by continuity.
After the velocities have been interpolated from CESM2's grid that W is noisy
and too strong (measured: 1.5 to 3.8 times CESM2's own `wo`, correlation 0.6
to 0.2). Here U and V are adjusted, level by level, by the smallest
irrotational correction that makes their divergence equal to the divergence
implied by CESM2's `wo`. Continuity then returns CESM2's W, and tracers stay
exactly conserved because the model still uses flux-form advection with a
non-divergent 3-D flow.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized


class LevelSolver:
    def __init__(self, g, masks, verbose=True):
        self.g, self.masks = g, masks
        nz, ny, nx = masks["wet3"].shape
        self.Au = g.Ax * masks["u_open"]                       # (nz, ny, nx+1)
        self.Av = g.Ay * masks["v_open"]                       # (nz, ny+1, nx)
        self.levels = []
        for k in range(nz):
            wet = masks["wet3"][k]
            n = int(wet.sum())
            if n == 0:
                self.levels.append(None); continue
            idx = -np.ones((ny, nx), np.int64); idx[wet] = np.arange(n)
            cu = self.Au[k] / g.dx_u                           # conductance of east-west faces (ny, nx+1)
            cv = self.Av[k] / g.dy_v                           # (ny+1, nx)
            rows, cols, vals = [], [], []
            # east face of cell i joins i and i+1 (periodic)
            a, b, c = idx, np.roll(idx, -1, axis=1), cu[:, 1:]
            m = (c > 0) & (a >= 0) & (b >= 0)
            rows += [a[m], b[m], a[m], b[m]]; cols += [b[m], a[m], a[m], b[m]]; vals += [-c[m], -c[m], c[m], c[m]]
            a, b, c = idx[:-1], idx[1:], cv[1:-1]              # north face joins j and j+1
            m = (c > 0) & (a >= 0) & (b >= 0)
            rows += [a[m], b[m], a[m], b[m]]; cols += [b[m], a[m], a[m], b[m]]; vals += [-c[m], -c[m], c[m], c[m]]
            L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
            ncomp, lab = connected_components(L, directed=False)
            eps = 1.0e-9 * L.diagonal().mean()
            self.levels.append(dict(idx=idx, wet=wet, lab=lab, ncomp=ncomp, solve=factorized((L + eps * sp.identity(n)).tocsc())))
        if verbose:
            print(f"  flow correction: {sum(l is not None for l in self.levels)} levels factorised")

    def correct(self, U, V, Wt):
        """U (nz, ny, nx+1), V (nz, ny+1, nx) [m/d]; Wt (nz+1, ny, nx) target W, positive up.

        Returns corrected U, V whose continuity W equals Wt (after Wt has been masked at the
        sea floor and its area mean removed on every level and basin, as a closed domain requires).
        """
        g, mk = self.g, self.masks
        Wt = np.nan_to_num(np.asarray(Wt, float)) * mk["w_open"]
        Wt[0] = 0.0
        Uc, Vc = np.array(U, float), np.array(V, float)
        Uc[:, :, -1] = Uc[:, :, 0]                            # one value on the periodic seam
        Qa = ((Uc[:, :, 1:] * self.Au[:, :, 1:] - Uc[:, :, :-1] * self.Au[:, :, :-1])
              + (Vc[:, 1:] * self.Av[:, 1:] - Vc[:, :-1] * self.Av[:, :-1]))
        Qt = (Wt[1:] - Wt[:-1]) * g.Ah[None]
        for k, lev in enumerate(self.levels):
            if lev is None:
                continue
            r = (Qt[k] - Qa[k])[lev["wet"]]
            mean = np.bincount(lev["lab"], weights=r, minlength=lev["ncomp"]) / np.bincount(lev["lab"], minlength=lev["ncomp"])
            phi_w = lev["solve"](r - mean[lev["lab"]])
            phi = np.zeros(lev["wet"].shape); phi[lev["wet"]] = phi_w
            dU = -(phi - np.roll(phi, 1, axis=1)) / g.dx_u[:, :-1] * mk["u_open"][k][:, :-1]   # faces 0..nx-1
            Uc[k, :, :-1] += dU
            Uc[k, :, -1] = Uc[k, :, 0]
            Vc[k, 1:-1] += -(phi[1:] - phi[:-1]) / g.dy_v[1:-1] * mk["v_open"][k][1:-1]
        return Uc, Vc


def w_to_interfaces(w_centres, g):
    """(nz, ny, nx) at cell centres -> (nz+1, ny, nx) at interfaces, zero at the surface and the last interface."""
    w = np.nan_to_num(np.asarray(w_centres, float))
    a = ((g.zw[1:-1] - g.zc[:-1]) / (g.zc[1:] - g.zc[:-1]))[:, None, None]
    out = np.zeros((g.nz + 1,) + w.shape[1:])
    out[1:-1] = (1.0 - a) * w[:-1] + a * w[1:]
    return out
