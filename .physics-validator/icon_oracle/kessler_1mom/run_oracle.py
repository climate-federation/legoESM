"""Bank the Kessler oracle, also comparing the full driver replay bitwise."""
import argparse
import hashlib
import json
from pathlib import Path

import netCDF4
import numpy as np

import fixtures
from oracle import COEF_NAMES, DRIVER_INIT, bits, OUT_KEYS, Oracle, driver_arrays, driver_opts


def main():
    parser = argparse.ArgumentParser()
    for name in ("library", "input", "driver_output", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    oracle = Oracle(args.library)
    args.out.mkdir(parents=True, exist_ok=True)
    base = fixtures.synthetic()
    opts, variants = fixtures.variants()
    real = driver_arrays(args.input)
    cases = [(name, base, dict(DRIVER_INIT, **init), dict(opts, **flags))
             for name, init, flags in variants]
    edges = fixtures.switch_edges(oracle.init(**DRIVER_INIT)["zvz0r0"])
    cases.append(("switch_edges", edges, DRIVER_INIT, dict(opts, ivend=edges["t"].shape[0])))
    cases.append(("icon_input_kessler_1", real, DRIVER_INIT, driver_opts(real["t"].shape[0])))
    meta = {}
    for name, fields, init, flags in cases:
        initialized = oracle.init(**init)
        coefs = [initialized[k] for k in COEF_NAMES]
        out = oracle.run(fields, flags)
        if fields is real:
            names = dict(t="ta", qv="hus", qc="clw", qr="qr", prr_gsp="prr",
                         qrsflux="qrsflux", ddt_tend_t="ddt_ta", ddt_tend_qv="ddt_hus",
                         ddt_tend_qc="ddt_clw")
            with netCDF4.Dataset(args.driver_output) as ds:
                ds.set_auto_mask(False)
                # ICON defines ddt_qr but never writes it for igscp=9 (driver line 531).
                np.testing.assert_array_equal(ds["ddt_qr"][:], netCDF4.default_fillvals["f8"])
                for k, var in names.items():
                    np.testing.assert_array_equal(bits(out[k]), bits(ds[var][:].T), err_msg=k)
            print(f"ICON driver replay {len(names)}/{len(names)} fields bitwise")
        # Bank inputs, outputs and input hashes so the comparison runs offline.
        data = {f"in_{k}": v for k, v in fields.items()}
        data.update({f"out_{k}": out[k] for k in OUT_KEYS})
        np.savez_compressed(args.out / f"{name}.npz", coefs=coefs, **data)
        meta[name] = dict(init=init, opts=flags, sha256={
            f"in_{k}": hashlib.sha256(bits(v).tobytes()).hexdigest() for k, v in fields.items()})
        print(f"banked {name} {fields['t'].shape}")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
