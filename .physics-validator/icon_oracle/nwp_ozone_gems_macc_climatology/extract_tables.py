"""Mechanical extraction from the pinned ICON 2026.10 sources (RULES.md O3, O4; votes V3, V4).

    python extract_tables.py <icon_src_dir> <out_dir>

Writes into <out_dir>:
  icon_o3_gems_macc.npz   rghg7, rghg7_macc (64 lat, 91 lev, 12 month), zrefp(91), zmday(12),
                          zytime(12): every Fortran literal converted with Python ``float`` (both
                          are correctly rounded decimal -> binary64 conversions). run_oracle.py
                          ``tables`` compares every value bitwise with the compiled ICON code.
  icon_o3_gems_macc.json  provenance sidecar.
  gems_params.inc         mo_o3_util.f90:1112-1148 byte for byte (INCLUDEd by oracle_wrapper.f90).
  tune_ozone.inc          mo_atm_phy_nwp_config.f90:588-699 byte for byte (same).
No number is typed here: the script only moves text and parses literals.
"""
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

ICON_COMMIT = "7de853356c97db40d9f57105c58e72c3bf822cb0"
ICON_SHA256 = {  # release-2026.10 at ICON_COMMIT
    "atm_phy_schemes/mo_o3_util.f90":
        "2f0b05ea72a46bfeadadbc854049428cadd17810f1ffc7eda4b3d788f329e5b9",
    "atm_phy_schemes/mo_o3_gems_data.f90":
        "499e064f6c4f8e69ef9f250571b521ce37a9a280ec6b282f75be891587c0fe7a",
    "atm_phy_schemes/mo_o3_macc_data.f90":
        "74f21bf132bea1b1b7eb5f3f8a70437f60e781ad28eba05150456bb42f6bf554",
    "configure_model/mo_atm_phy_nwp_config.f90":
        "97d4c35d374785170588a3e95b381d9911b3ffd2a4db8483a1fdf3c15bdc1fd1",
}
# name -> (file, first line, last line, text the first line must start with, text the last line must end with)
SPANS = {
    "gems_params": ("atm_phy_schemes/mo_o3_util.f90", 1112, 1148,
                    "INTEGER , PARAMETER :: ilat=64,nlev_gems=91", "503640._wp /)"),
    "tune_ozone": ("configure_model/mo_atm_phy_nwp_config.f90", 588, 699,
                   "! Settings for ozone tuning", "ENDDO"),
}
NLAT, NLEV, NMONTH = 64, 91, 12
LITERAL = re.compile(r"([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][+-]?\d+)?)_(?:wp|JPRB)\b")
DATA = re.compile(r"^DATA\s+(\w+)\(:,\s*(\d+),\s*(\d+)\)\s*/(.*?)/\s*$", re.M | re.S)


def pinned(src, rel):
    raw = (src / rel).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != ICON_SHA256[rel]:
        raise SystemExit(f"{rel}: sha256 {sha} != pinned {ICON_SHA256[rel]}")
    print(f"file {rel} sha256 {sha}")
    return raw.decode()


def literals(text):
    return [float(m.replace("D", "E").replace("d", "e")) for m in LITERAL.findall(text)]


def data_table(text, name):
    """rghg7-style table from the ``DATA name(:, lev, month) / 64 literals /`` statements."""
    out = np.full((NLAT, NLEV, NMONTH), np.nan)
    n = 0
    for var, lev, month, body in DATA.findall(text):
        if var != name:
            raise SystemExit(f"unexpected DATA target {var}")
        vals = literals(body)
        rest = LITERAL.sub("", body).replace("&", "").replace(",", "").split()
        if len(vals) != NLAT or rest:
            raise SystemExit(f"{name}(:,{lev},{month}): {len(vals)} literals, unparsed text {rest[:3]}")
        k, m = int(lev) - 1, int(month) - 1
        if not np.isnan(out[0, k, m]):
            raise SystemExit(f"{name}(:,{lev},{month}) appears twice")
        out[:, k, m] = vals
        n += 1
    if n != NLEV * NMONTH or np.isnan(out).any() or text.count("DATA " + name) != n:
        raise SystemExit(f"{name}: {n} DATA statements parsed, {text.count('DATA ' + name)} in the file")
    return out


def parameter_array(text, name, size):
    """``REAL(wp), PARAMETER :: name(..) = (/ literals /)`` inside the gems_params span."""
    m = re.search(rf"::\s*{name}\(\w+\)\s*=\s*\(/(.*?)/\)", text, re.S)
    vals = literals(m.group(1))
    rest = LITERAL.sub("", m.group(1)).replace("&", "").replace(",", "").split()
    if len(vals) != size or rest:
        raise SystemExit(f"{name}: {len(vals)} literals, unparsed text {rest[:3]}")
    return np.array(vals)


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text = {rel: pinned(src, rel) for rel in ICON_SHA256}
    span_sha = {}
    for name, (rel, first, last, head, tail) in SPANS.items():
        lines = text[rel].splitlines(keepends=True)[first - 1:last]
        if not lines[0].strip().startswith(head) or not lines[-1].strip().endswith(tail):
            raise SystemExit(f"span {name}: {rel}:{first}-{last} does not start/end as pinned")
        span = "".join(lines)
        (out / f"{name}.inc").write_text(span)
        span_sha[name] = hashlib.sha256(span.encode()).hexdigest()
        print(f"  span {rel}:{first}-{last} {name}.inc sha256 {span_sha[name]}")
    params = "".join(text["atm_phy_schemes/mo_o3_util.f90"].splitlines(keepends=True)[1111:1148])
    arrays = {
        "rghg7": data_table(text["atm_phy_schemes/mo_o3_gems_data.f90"], "rghg7"),
        "rghg7_macc": data_table(text["atm_phy_schemes/mo_o3_macc_data.f90"], "rghg7_macc"),
        "zrefp": parameter_array(params, "zrefp", NLEV),
        "zmday": parameter_array(params, "zmday", NMONTH),
        "zytime": parameter_array(params, "zytime", NMONTH),
    }
    np.savez_compressed(out / "icon_o3_gems_macc.npz", **arrays)
    meta = {
        "description": "ICON 2026.10 NWP ozone climatology tables for radiation (irad_o3 = 7, 9, 79, 97): "
                       "GEMS (IFS 37r2 su_gozoclim) and MACC (IFS 41r1) monthly zonal-mean ozone volume "
                       "mixing ratio [mol/mol] on 64 latitudes (-88.59375 .. 88.59375 deg, south to north) "
                       "x 91 pressure levels, with the level pressures zrefp [Pa] and the month tables "
                       "zmday [day], zytime [min] of calc_o3_gems",
        "icon_commit": ICON_COMMIT,
        "source_sha256": {f"src/{rel}": sha for rel, sha in ICON_SHA256.items() if "o3" in rel},
        "extracted_by": ".physics-validator/icon_oracle/nwp_ozone_gems_macc_climatology/extract_tables.py",
        "license": "Apache-2.0 (ECMWF; modified for ICON)",
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype),
                       "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()}
                   for k, v in arrays.items()},
    }
    (out / "icon_o3_gems_macc.json").write_text(json.dumps(meta, indent=1) + "\n")
    for k, v in arrays.items():
        print(f"  array {k} {v.shape} sha256 {meta['arrays'][k]['sha256']}")
    print(f"RESULT extract {sum(v.size for v in arrays.values())} values written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
