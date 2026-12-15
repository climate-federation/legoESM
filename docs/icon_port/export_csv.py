import json, csv, sys, datetime, pathlib
d = pathlib.Path(__file__).parent
inv = json.load(open(d / "icon_inventory.json"))
F = ["ported", "oracle_match", "differentiable", "tested"]
with open(d / "routines.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["scheme", "routine", "file", "line"] + F + ["note"])
    for s, rs in inv["schemes"].items():
        for r in rs: w.writerow([s, r["name"], r["file"], r["line"]] + [int(r[k]) for k in F] + [r.get("note", "")])
rows = [r for rs in inv["schemes"].values() for r in rs]
h = d / "history.csv"; new = not h.exists()
with open(h, "a", newline="") as f:
    w = csv.writer(f)
    if new: w.writerow(["date", "total"] + F)
    w.writerow([datetime.date.today().isoformat(), len(rows)] + [sum(r[k] for r in rows) for k in F])
