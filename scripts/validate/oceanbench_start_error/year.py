"""One-year run (the trainer's own probe) with changed settings: SETUP='{"static": {...}, "values": {...}}'."""
import json, os, sys
sys.path[:0] = [os.environ["REPO"] + "/scripts/run"]
import train_ocean_wb_physics as T

S = json.loads(os.environ["SETUP"]); probe = T.ens_probe; assert not set(S["static"]) & set(S["values"])
T.ens_probe = lambda a, O, params, base_cfg, state0, run_day, *rest: probe(a, O, params, base_cfg, state0, lambda c, cfg, f: run_day(c, cfg.replace_flat(**S["static"], **S["values"]), f), *rest)
print("SETUP", S, flush=True); T.main(sys.argv[1:])
