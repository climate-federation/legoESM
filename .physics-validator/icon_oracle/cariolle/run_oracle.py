"""Bank paired inputs and compiled ICON outputs for the real and synthetic tables."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
from legoesm.atmosphere.physics.radiation import ozone_cariolle as oc

from legoesm import constants

ROOT = Path(__file__).resolve().parents[3]
IFS_FIXTURE = ROOT / "tests/atmosphere/oracle_fixtures/ifs_wms_ozone.npz"
CASES = ("real", "synthetic")


def fixture(name):
    with np.load(IFS_FIXTURE) as z:
        data = {k: z[f"L32_{k}"] for k in ("T", "p_full", "p_half", "lat")}
        data["ozone"], data["mu0"] = z["L32_PO3"], z["L32_PMU0"]
    with np.load(oc.CARIOLLE_FILE) as z:
        lat_deg, plev = z["lat_deg"], z["p_std_full"].astype(np.float64)
    data["p_full"][0, 0] = (data["p_half"][0, 0] + plev[0]) / 2
    data["p_full"][-1, -1] = (data["p_half"][-1, -1] + plev[-1]) / 2
    # Interior knot and an exact daylight cutoff; retain both day and night.
    data["p_full"][1, 3] = plev[3]
    data["mu0"][[0, 1, -1]] = [0.0, oc.ICON_DAYLIGHT_COSINE, 0.5]
    data["T"][[0, 1, -1], 1:4] = [194.95, 195.0, 195.05]
    data["mu0"][-2] = np.nextafter(oc.ICON_DAYLIGHT_COSINE, np.inf)
    data["T"][-2, 1:3] = [195.0, 195.025]

    if name == "real":
        k = oc.load_cariolle_coefficients(plev, lat_deg)
        coeff = oc.icon_cariolle_coefficients(k).transpose(1, 2, 0, 3)
    elif name == "synthetic":
        lat_deg = np.linspace(-88, 88, 65)
        plev = np.geomspace(plev[0], plev[-1], 91)
        # Distinct variation on each axis catches index, layout and weight errors.
        lat = (np.arange(lat_deg.size) / 64)[:, None, None]
        lev = (np.arange(plev.size) / 128)[None, :, None]
        month = np.arange(12)[None, None, :] / 16
        amplitude = 1 + lat + 2 * lev + 3 * month
        coeff = amplitude[..., None] * np.array(
            [2e-11, -1e-7, 8e-7, 2e-13, 60, 1e-32, 1e17, -8e-6])
        data["lat"][[0, -1]] = [-np.pi / 2, np.pi / 2]
    else:
        raise ValueError(f"unknown fixture {name!r}")

    # Padded Fortran month 0 (December) and month 1 (January).
    w1 = oc.cariolle_month_weights(1.0)[2]
    return dict(data, coeff=coeff, lat_deg=lat_deg, plev=plev, month1=np.int32(0),
                month2=np.int32(1), w1=w1, w2=1 - w1, g=constants.g)


def oracle(lib, data):
    d = ct.c_double
    i = ct.c_int
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
    call = ct.CDLL(str(lib)).oracle_cariolle
    call.restype = None
    call.argtypes = [i] * 4 + [d] * 3 + [real] * 13 + [integer, real, integer] + [real] * 7

    ncol, nlev = data["T"].shape
    nlatx, nlevx, nmonth, ncoeff = data["coeff"].shape
    ins = {key: np.array(data[key], dtype=np.float64, order="F")
           for key in ("lat_deg", "plev", "lat", "p_full", "p_half", "T", "ozone", "mu0")}
    ins["coeff"] = np.asfortranarray(data["coeff"].transpose(2, 1, 0, 3))
    before = {key: val.tobytes() for key, val in ins.items()}
    out = {
        "padded": np.full((nlatx + 2, nlevx, nmonth + 2, ncoeff), np.nan, order="F"),
        "geometry": np.full(nlatx + 2, np.nan),
        "delta_lat": np.full((), np.nan),
        "lat_weights": np.full((ncol, 2), np.nan, order="F"),
        "lat_indices": np.full((ncol, 2), -1, dtype=np.int32, order="F"),
        "p_weights": np.full((ncol, nlev, 2), np.nan, order="F"),
        "p_indices": np.full((ncol, nlev, 2), -1, dtype=np.int32, order="F"),
    }
    for key in ("vmr", "vmr2molm2", "init_o3", "column", "column_up", "source", "tendency"):
        out[key] = np.full((ncol, nlev), np.nan, order="F")
    call(ncol, nlev, *(int(data[k]) for k in ("month1", "month2")),
         *(float(data[k]) for k in ("w1", "w2", "g")), ins["coeff"], *(
             ins[k] for k in ("lat_deg", "plev", "lat", "p_full", "p_half", "T", "ozone", "mu0")),
         *out.values())
    if any(val.tobytes() != before[key] for key, val in ins.items()):
        raise RuntimeError("Oracle modified its input arrays")
    if not all(np.isfinite(val).all() for val in out.values()):
        raise RuntimeError("Oracle produced non-finite values")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory with real/ and synthetic/ libraries")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in CASES:
        data = fixture(name)
        out = oracle(args.build / name / "liboracle.so", data)
        np.savez_compressed(args.out / f"{name}.npz", **data,
                            **{f"out_{key}": val for key, val in out.items()})
        print(f"RESULT banked {name}: {data['coeff'].shape[:2]} table, "
              f"{data['T'].shape[0]} columns, {len(out)} oracle arrays")


if __name__ == "__main__":
    main()
