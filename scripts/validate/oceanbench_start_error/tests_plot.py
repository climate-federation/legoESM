"""Two test cases of the main code with the old and the corrected vertical form: the front channel (known blow-up) and the stored strong-wind speeds of test_pgf_tiers."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/work/bb1596/b381103/diffESM/oceanbench_retrain"; d = json.load(open(f"{B}/vertmom/front.json")); O, N = "#D55E00", "#0072B2"
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
for name, lab, c, ls in (("default Coriolis, old vertical form", "old form", O, "-"), ("default Coriolis, corrected vertical form", "corrected form", N, "-"), ("energy-conserving Coriolis, corrected vertical form", "either form with the energy-conserving Coriolis scheme", "#000000", "--")):
    y = np.array(d["top"][name], float); y = np.where(np.isfinite(y), y, np.nan); x = np.arange(1, len(y) + 1) * d["dt"] / 86400; ax[0].semilogy(x, y, color=c, ls=ls, lw=2.6, label=lab); print(lab, "peak", np.nanmax(y), "last day", x[-1])
    if len(y) < 1000: ax[0].plot(x[-1], np.nanmax(y), "x", color=c, ms=12, mew=3)
ax[0].set(xlabel="day of run", ylabel="fastest current (m/s)", title="Front released from rest on 22.5-degree rows, no wind:\nslower growth, but its own defect (Coriolis scheme) remains", ylim=(1e-3, 2e3)); ax[0].legend(frameon=False, loc="upper left")
C = ("seamount, strong wind,\npressure scheme A", "seamount, strong wind,\npressure scheme B", "flat bottom,\nweaker wind"); old, new = (24.988, 21.620, 2.4645), (2.557, 2.569, 1.3007)
for q, v, c, lab in ((-.2, old, O, "old form (value stored in the test)"), (.2, new, N, "corrected form")): b = ax[1].bar(np.arange(3) + q, v, .38, color=c, label=lab); [ax[1].text(p.get_x() + .19, h + .4, f"{h:.1f}", ha="center") for p, h in zip(b, v)]
ax[1].set_xticks(range(3), C); ax[1].set(ylabel="fastest current (m/s)", title="Wind-driven test cases of the main code (stored speeds)"); ax[1].legend(frameon=False)
[a.spines[["top", "right"]].set_visible(False) for a in ax]; fig.savefig(f"{B}/persist27/tests.png", dpi=110); print("TESTS_DONE")
