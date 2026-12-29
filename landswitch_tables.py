"""tables.py: the tables of the pull request (markdown), means over sites, from out/score.json and out/plate.*.json."""
import json, os  # noqa: E401
D = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(D + "/out/score.json")); T, C = R["towers"], R["cells"]  # noqa: E702
ARMS = [a for a in ("A", "Bc", "B", "Cc", "Kc", "S", "Ks") if os.path.exists(f"{D}/out/plate.{a}.json")]; P = {a: json.load(open(f"{D}/out/plate.{a}.json")) for a in ARMS}  # noqa: E702
FOREST = ["FI-Hyy", "DE-Tha", "DE-Hai", "BE-Vie", "CH-Dav", "RU-Fyo", "DK-Sor", "CZ-BK1", "NL-Loo", "BE-Bra"]; mean = lambda x: sum(x) / len(x)  # noqa: E731,E702
g = next(k for k in P["A"]["FI-Hyy"] if k.startswith("G 0.04")).rsplit(" ", 1)[0]; print("| rms error of daily means, forests / open sites |", " | ".join(ARMS), "|")  # noqa: E702
for name, key, q in ((g + " days with snow", g + " snow", "rmse"), (g + " year", g + " year", "rmse"), (g + " Jun-Aug", g + " Jun-Aug", "rmse"), ("G surface year", "G surface year", "rmse"), ("G surface snow", "G surface snow", "rmse"), ("T5 snow", "T5 0.05 m snow", "rmse"), ("T5 snow bias", "T5 0.05 m snow", "bias"), ("T5 Dec-Feb", "T5 0.05 m Dec-Feb", "rmse"), ("T5 year", "T5 0.05 m year", "rmse")):
    f, o = ([s for s in P["A"] if (s in FOREST) == b and all(key in P[a][s] for a in ARMS)] for b in (True, False)); print(f"| {name}, {len(f)} / {len(o)} sites |", " | ".join(f"{mean([P[a][s][key][q] for s in f]):.1f} / {mean([P[a][s][key][q] for s in o]):.1f}" for a in ARMS), "|")  # noqa: E702
for v in ("H", "LE", "Rn"):
    f, o = ([s for s in T["A"] if (s in FOREST) == b and v in T["A"][s]] for b in (True, False)); print(f"| {v}, {len(f)} / {len(o)} sites |", " | ".join(f"{mean([T[a][s][v]['rmse'] for s in f]):.1f} / {mean([T[a][s][v]['rmse'] for s in o]):.1f}" for a in ARMS), "|")  # noqa: E702
for k in ("top5", "flip4", "flip2", "fallback", "rejected", "held"): print(f"| towers {k} |", " | ".join(str(sum(T[a][s][k] for s in T[a])) for a in ARMS), "|")  # noqa: E701
arms = [a for a in ("A", "Bc", "B", "Bw", "Cc", "Kc", "Pc", "old_A", "old_O", "old_N", "old_P") if a + ".jan" in C and a + ".jul" in C]; print("\n| January / July |", " | ".join(arms), "|")  # noqa: E702
for k in ("top10", "skin5", "flip0.3", "flip0.5", "flip1", "flip2", "rejected", "fallback", "held"): print(f"| {k} |", " | ".join(f"{C[a + '.jan'][k]} / {C[a + '.jul'][k]}" for a in arms), "|")  # noqa: E701
