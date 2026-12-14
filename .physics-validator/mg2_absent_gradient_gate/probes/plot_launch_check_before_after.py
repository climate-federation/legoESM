"""Launch-check gradient size per rehearsal step, before vs after the limiter derivative fix.  argv: after-log, out.png"""
import re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
def norms(path):
    return {int(k): float(v) for k, v in re.findall(r"k=(\d+) global grad norm=(\S+)", open(path, errors="replace").read())}
b = norms("/scratch/b/b381103/nrprof/diaggate_29718630.txt"); a = norms(sys.argv[1])
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.semilogy([k + 1 for k in sorted(b)], [b[k] for k in sorted(b)], "o-", color="#D55E00", label="before fix (%d steps)" % len(b))
if a:
    ax.semilogy([k + 1 for k in sorted(a)], [a[k] for k in sorted(a)], "s-", color="#0072B2", label="after fix (%d steps)" % len(a))
ax.axhline(1.0, color="0.4", ls="--", lw=1, label="clipping threshold (1)")
ax.set_xlabel("rehearsal optimizer step"); ax.set_ylabel("total gradient size (norm over all parameters)")
ax.set_ylim(1e-1, 1e20); ax.grid(alpha=.3)
ax.set_title("Classical model launch check: T63 L32, 16 GPUs, ERA5 data, real optimizer steps\n"
             "before vs after the crystal-number limiter derivative fix (14 Dec)", fontsize=10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=140); print("saved", sys.argv[2], "after:", a)
