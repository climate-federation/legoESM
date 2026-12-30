import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("score.json")); D = list(r); m = lambda a, q: np.mean([r[d][a]["day6"][q] for d in D]); c = lambda a, q: 100 * (m(a, q) / m("trained", q) - 1)
z = np.abs(np.load(f"/scratch/b/b381103/ob_weight/trained_{D[0]}/target.npz")["z_full"]); P = lambda a: np.mean([r[d][a]["prof"] for d in D], 0)
A = [("untrained", "all eight parameters"), ("back_K_v", "background vertical mixing"), ("back_A_v", "background vertical friction"), ("back_K_h", "eddy mixing"), ("back_A_h", "sideways friction (Laplacian)"), ("back_B_h", "sideways friction (biharmonic)"), ("back_C_smag_lap", "flow-dependent friction"), ("back_bottom_drag_r", "bottom drag"), ("back_bottom_drag_bg_velocity", "bottom drag background speed")]
Q = [("T", "surface temperature"), ("T100", "97 m temperature"), ("S", "surface salinity"), ("uv", "surface current"), ("eta", "sea level")]
fig, ax = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")


def bars(p, names, v):
    y = np.arange(len(v)); v = np.array(v); p.barh(y, v, .62, color=np.where(v < 0, "#0072B2", "#E69F00")); p.axvline(0, color="black", lw=1); p.set_yticks(y, names); p.invert_yaxis(); g = np.ptp(np.append(v, 0)); p.set_xlim(min(v.min(), 0) - .15 * g, max(v.max(), 0) + .15 * g)
    for i, x in zip(y, v): p.annotate(f"{x:+.1f} %", (x, i), xytext=(4 if x >= 0 else -4, 0), textcoords="offset points", ha="left" if x >= 0 else "right", va="center", fontsize=9)
    p.grid(axis="x", alpha=.3); p.set_xlabel("change of the day-6 error [%] (blue: smaller)")


bars(ax[0], [n for _, n in A], [c(a, "T") for a, _ in A]); ax[0].set_title("Surface temperature: one parameter put back\nto its untrained value")
bars(ax[1], [n for _, n in Q], [c("back_K_v", q) for q, _ in Q]); ax[1].set_title("Only background vertical mixing put back:\neffect on all fields")
p = ax[2]; k = z < 300; p.plot(100 * (P("back_K_v") / P("trained") - 1)[k], z[k], "o-", color="#D55E00", lw=2, ms=5); p.axvline(0, color="black", lw=1); p.axhline(6.5, color="0.4", ls=":", lw=1.5); p.annotate("better above about 6 m, worse below", (14.5, 6.5), xytext=(0, 6), textcoords="offset points", ha="right", fontsize=10)
p.set_yscale("log"); p.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"]); p.minorticks_off(); p.invert_yaxis(); p.grid(alpha=.3); p.set(title="Only background vertical mixing put back:\ntemperature error by depth", xlabel="change of the day-6 error [%] (left: smaller)", ylabel="depth [m]")
fig.suptitle("What makes the surface temperature worse after training? Change against the trained model, mean of the four training dates, one 10-day forecast each", fontsize=13)
fig.savefig("fig1.png", dpi=90); print("FIG_DONE")
