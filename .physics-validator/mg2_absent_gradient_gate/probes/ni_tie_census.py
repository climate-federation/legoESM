"""Open item: does a nonzero N_i tangent ever enter a cell with N_i == 0 exactly and ice mass present?"""
import glob, sys
import numpy as np
d = sys.argv[1]
for f in sorted(glob.glob(f"{d}/in_002_*.npz")):
    z = np.load(f)
    names = [str(n) for n in z["names"]]
    g = lambda n: (z[f"x{names.index(n)}"], z[f"t{names.index(n)}"])
    (ni, dni), (qi, dqi) = g("[0][2].N_i"), g("[0][2].q_i")
    ice = qi > 1e-18
    tie = ice & (ni == 0.0)
    neg = ice & (ni < 0.0)
    live = tie & (dni != 0.0)
    print(f"{f[-9:-4]} cells {ni.size} ice {ice.sum()} ice&N_i==0 {tie.sum()} ice&N_i<0 {neg.sum()} "
          f"tie&dN_i!=0 {live.sum()} max|dN_i| at tie {np.abs(dni[tie]).max() if tie.any() else 0:.3e} "
          f"max|dN_i| all {np.abs(dni).max():.3e} max|dq_i| at tie {np.abs(dqi[tie]).max() if tie.any() else 0:.3e}", flush=True)
