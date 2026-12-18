import json, csv, sys, datetime, pathlib
d = pathlib.Path(__file__).parent
inv = json.load(open(d / "icon_inventory.json"))
F = ["ported", "oracle_match", "differentiable", "tested"]
with open(d / "routines.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["scheme", "routine", "file", "line"] + F + ["note"])
    for s, rs in inv["schemes"].items():
        for r in rs: w.writerow([s, r["name"], r["file"], r["line"]] + [int(r[k]) for k in F] + [r.get("note", "")])
rows = [r for rs in inv["schemes"].values() for r in rs]
h = d / "history.csv"
today = datetime.date.today().isoformat()
old = list(csv.reader(open(h))) if h.exists() else [["date", "total"] + F]
hist = [old[0]] + [r for r in old[1:] if r[0] != today]  # a rerun on the same date replaces its row
hist.append([today, len(rows)] + [sum(r[k] for r in rows) for k in F])
with open(h, "w", newline="") as f:
    csv.writer(f).writerows(hist)
