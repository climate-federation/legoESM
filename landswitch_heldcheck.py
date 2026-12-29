"""heldcheck.py: does a held half hour hand its radiation back to the air?  h must be (1-albedo) sw + eps (lw - sigma T^4) with the skin of the step before."""
import glob
import numpy as np
s = 5.670374419e-8
for f in sorted(glob.glob("/work/bb1596/b381103/diffESM/landswitch_jan10/a/*/rec/rec.*.npz")):
    z = np.load(f); own = z["owned"].astype(bool)
    for i, c in zip(*np.nonzero((z["held"] > .5) & own)):
        g = lambda k, j=0: float(z[k][i + j, c])  # noqa: E731
        T = g("skin"); net = lambda a, e: (1 - a) * g("sw") + e * (g("lw") - s * T ** 4)  # noqa: E702,E731
        print(f[-32:], i, "sw %.2f lw %.2f skin %.3f (step before %.3f) h %.2f le %.2f | recorder: rn %.2f g %.2f open %.2f, storage change %.2e, water open %.1e, runoff-rain %.1e" % (g("sw"), g("lw"), T, g("skin", -1) if i else np.nan, g("h"), g("le"), g("rn"), g("g"), g("open_surface"), g("store") - g("store", -1), g("open_water"), g("runoff") - g("rain")))
        print("   radiation left for the air with emissivity 0.96 to 1:", [(a, round(net(a, .96), 2), round(net(a, 1.), 2)) for a in (.1, .12, .14, .16, .18)], "| the sensible heat explains albedo", [round(1 - (g("h") - e * (g("lw") - s * T ** 4)) / g("sw"), 3) for e in (.96, .98, 1.)])
