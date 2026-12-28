"""The spot that runs away (0.5N 130.5E) in the first arm of hot.py: columns, sea level, walls, energy terms (README.txt)."""
import numpy as np
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; z = np.load(f"{P}/hot/hot_fourth-order.npz"); zb = np.r_[0, np.cumsum(np.loadtxt(f"{P}/hot/dz.txt"))]; w = np.load(f"{P}/hot/oras5_face_walls.npz")
raw = np.load("/work/bb1596/b309178/diffESM/ocean_wb/oras5_l75_cons/1993-06-06.npy", mmap_mode="r"); np.set_printoptions(linewidth=220, suppress=True); u, v, T, S, eta = (z[k] for k in ("u", "v", "T", "S", "eta")); print({k: z[k].shape for k in z.files})
J, I = slice(87, 95), slice(127, 135); print("rows", [j - 89.5 for j in range(87, 95)], "cells", list(range(127, 135)))
print("sea level (cm), model minus its mean here"); e = np.where(T[J, I, 0] != 0, 100 * eta[J, I], np.nan); print(np.round(e - np.nanmean(e), 1)); o = np.asarray(raw[300], float)[J, I]; print("sea level ORAS5 6 Jun (cm)"); print(np.round(100 * (o - np.nanmean(o)), 1))
print("open levels of cells (T not 0)"); print((T[J, I] != 0).sum(-1)); print("open levels of u faces (west side of cells 127..135)"); print((u[J, 127:136] != 0).sum(-1)); print("open levels of v faces (south side of rows 87..95)"); print((v[87:96, I] != 0).sum(-1))
print("walls u"); print(w["face_nlev_u"][J, 127:136]); print("walls v"); print(w["face_nlev_v"][87:96, I])
for name, q in (("u surface (m/s), west faces 127..135", u[J, 127:136, 0]), ("v surface (m/s), south faces, rows 87..95", v[87:96, I, 0]), ("u ORAS5 6 Jun", np.asarray(raw[150], float)[J, I]), ("v ORAS5 6 Jun", np.asarray(raw[225], float)[J, I]), ("T surface", T[J, I, 0]), ("T surface ORAS5", np.asarray(raw[0], float)[J, I]), ("S surface", S[J, I, 0]), ("S surface ORAS5", np.asarray(raw[75], float)[J, I])): print(name); print(np.round(q, 2))
j, i = np.unravel_index(np.abs(u[J, 127:136, 0]).argmax(), (8, 9)); j += 87; i += 127; print("fastest u face: row", j - 89.5, "face", i, "(", i - .5, "E)")
print("depth   u(i-1) u(i) u(i+1) | v s-w, s-e, n-w, n-e | T west, east | S west, east")
for k in list(range(0, 20, 2)) + list(range(20, 48, 3)): print(f"{zb[k + 1]:6.0f}", np.round(u[j, i - 1:i + 2, k], 2), np.round([v[j, i - 1, k], v[j, i, k], v[j + 1, i - 1, k], v[j + 1, i, k]], 2), np.round(T[j, i - 1:i + 1, k], 2), np.round(S[j, i - 1:i + 1, k], 2))
print("SPOT_DONE")
