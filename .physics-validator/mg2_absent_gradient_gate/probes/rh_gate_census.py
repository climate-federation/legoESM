"""How often is the Rutledge-Hobbs snow->graupel gate (q_s >= 1e-4 & q_c >= 5e-4) open on the saved Morrison calls?"""
import glob, sys
import numpy as np
d = sys.argv[1]
tot = np.zeros(4, int); best = 0.0
for f in sorted(glob.glob(f"{d}/in_002_*.npz")):
    z = np.load(f)
    names = [str(n) for n in z["names"]]
    g = lambda n: z[f"x{names.index(n)}"]
    qc, qs, T = g("[0][2].q_c"), g("[0][2].q_s"), g("[0][0]")
    a, b = qs >= 1e-4, qc >= 5e-4
    # closeness: the larger of the two shortfalls in decades (0 = gate open)
    short = np.maximum(np.log10(1e-4 / np.maximum(qs, 1e-30)), np.log10(5e-4 / np.maximum(qc, 1e-30)))
    short = np.maximum(short, 0.0)
    tot += [qc.size, a.sum(), b.sum(), (a & b).sum()]
    print(f"{f[-9:-4]} qs>=1e-4 {a.sum():6d} qc>=5e-4 {b.sum():5d} both {(a&b).sum():4d} "
          f"max qc {qc.max():.2e} max qs {qs.max():.2e} max qc where qs ok {qc[a].max() if a.any() else 0:.2e} "
          f"max qs where qc ok {qs[b].max() if b.any() else 0:.2e} "
          f"cells within 0.1/0.3/1 decade of open: {(short<0.1).sum()}/{(short<0.3).sum()}/{(short<1).sum()} "
          f"T range of first arg {T.min():.0f}-{T.max():.0f}", flush=True)
print("TOTAL cells, qs ok, qc ok, both:", tot)
