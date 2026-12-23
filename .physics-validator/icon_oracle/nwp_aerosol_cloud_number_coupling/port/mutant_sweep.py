"""Which one-site changes of the ICON aerosol / cloud-number port do the banked fixtures catch?

    python mutant_sweep.py FIXTURE_DIR [--jobs N]          every mutant of MUTANTS, N at a time
    python mutant_sweep.py FIXTURE_DIR --one LABEL         (child) run one mutant

Each mutant replaces ONE source span of icon_aerosol_cloud_number.py (the span must occur exactly
once); the changed source is loaded in place of the module in a child process (no file is written),
and port/compare_port.py --libm runs on it.  CAUGHT = the comparison completed and is not bitwise
(exit 4); NOT CAUGHT = it is still bitwise on every fixture (exit 0): no banked fixture discriminates
that change, which RULES.md lists as UNCOVERED at value level.  A crash is reported as CRASH and
proves nothing.  Mutants with a "pytest" target are judged by that test instead (CAUGHT = it fails).
Run under XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' and x64.
The script prints what happened; what it means is written in RULES.md."""
import argparse
import importlib.util
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = "legoesm.atmosphere.physics.microphysics.icon_aerosol_cloud_number"
TEST = str(HERE.parents[3] / "tests" / "atmosphere" / "test_icon_aerosol_cloud_number_oracle.py")
# label: (what changes, old span, new span[, pytest node id])
MUTANTS = {
    "assoc4d": ("4-D log interpolation: a*(b*c) for (a*b)*c",
                "* tab.odx3\n                 * (lncn_loc - tab.x3[ku]))", "* (tab.odx3\n                 * (lncn_loc - tab.x3[ku])))"),
    "assoc2d": ("2-D log interpolation: a*(b*c) for (a*b)*c",
                "* tab.odx1 * (lncn_loc - tab.x1[ku]))", "* (tab.odx1 * (lncn_loc - tab.x1[ku])))"),
    "reset_factor1": ("reset threshold eps for 2*eps", "_SK_RESET_FACTOR = 2.0 ", "_SK_RESET_FACTOR = 1.0 "),
    "reset_le": ("4-D reset: nccn <= 2*eps for nccn < 2*eps",
                 "    nccn = hilf4[0] + (hilf4[1] - hilf4[0]) * tab.odx4 * (wcb_loc - tab.x4[lu])\n"
                 "    nccn = fmin_gf10(nccn, ncn)\n    return jnp.where(nccn < c[\"sk_reset\"]",
                 "    nccn = hilf4[0] + (hilf4[1] - hilf4[0]) * tab.odx4 * (wcb_loc - tab.x4[lu])\n"
                 "    nccn = fmin_gf10(nccn, ncn)\n    return jnp.where(nccn <= c[\"sk_reset\"]"),
    "floor_trunc": ("FLOOR taken as truncation", "return jnp.floor(x).astype(jnp.int32)", "return x.astype(jnp.int32)"),
    "tegen_z_lt": ("Tegen profile: z < z0 for z <= z0", "jnp.where(z <= z0,", "jnp.where(z < z0,"),
    "cams_lower_w": ("CAMS: updraft of the lower interface for the upper one",
                     "w[:, :nlev][sl]", "w[:, 1:][sl]"),
    "cams_species_order": ("CAMS: species summed 11..1 for 1..11",
                           "for j in range(_N_CAMS):", "for j in reversed(range(_N_CAMS)):"),
    "cams_maxval_range": ("CAMS: column maximum over the levels up to k_end only for all levels",
                          "jnp.max(qnc, axis=1)", "jnp.max(qnc[:, :k_end], axis=1)"),
    "cdnc_ratio_ge": ("inversion gate: pressure ratio >= 0.925 for > 0.925",
                      "(p_inv / pres_sfc > c[\"cdnc_sigma_inv\"])", "(p_inv / pres_sfc >= c[\"cdnc_sigma_inv\"])"),
    "cdnc_eis_ge": ("inversion gate: eis >= tune_sc_eis for >", "& (eis > tune_sc_eis)", "& (eis >= tune_sc_eis)"),
    "cdnc_kcinv_le": ("inversion gate: kc_inv <= nlev for kc_inv < nlev",
                      "(kc_inv < nlev - 1)", "(kc_inv <= nlev - 1)"),
    "cdnc_pinv_gt": ("stratocumulus factor: pres > pinv for pres >= pinv", "jnp.where(pres >= pinv,", "jnp.where(pres > pinv,"),
    "cdnc_bg_49": ("background number: 49e6 for 50e6", "_CDNC_NCN_BG = 50.0e6", "_CDNC_NCN_BG = 49.0e6"),
    "simple_fill": ("simple activation: cells outside the column range filled with -999 (not the caller's)",
                    "    return jnp.asarray(cloud_num).at[sl].set(fmax_gf10(c[\"cloud_num_min\"], val))",
                    "    return jnp.full_like(cloud_num, -999.0).at[sl].set(fmax_gf10(c[\"cloud_num_min\"], val))"),
    "simple_fill_pytest": ("the same change, judged by the port's own test of untouched cells",
                           "    return jnp.asarray(cloud_num).at[sl].set(fmax_gf10(c[\"cloud_num_min\"], val))",
                           "    return jnp.full_like(cloud_num, -999.0).at[sl].set(fmax_gf10(c[\"cloud_num_min\"], val))",
                           TEST + "::test_cells_icon_does_not_write_keep_the_callers_values"),
}


def child(fixture_dir, label):
    what, old, new, *target = MUTANTS[label]
    spec = importlib.util.find_spec(MODULE)
    src = Path(spec.origin).read_text()
    if src.count(old) != 1:
        raise SystemExit(f"mutant {label}: span occurs {src.count(old)} times, expected 1")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = mod
    exec(compile(src.replace(old, new), spec.origin, "exec"), mod.__dict__)  # noqa: S102 (own source, one span changed)
    pkg = importlib.import_module(MODULE.rpartition(".")[0])
    setattr(pkg, MODULE.rpartition(".")[2], mod)
    if target:
        import pytest
        return 4 if pytest.main(["-q", "-p", "no:cacheprovider", target[0]]) == 1 else 0
    cspec = importlib.util.spec_from_file_location("compare_port", HERE / "compare_port.py")
    cp = importlib.util.module_from_spec(cspec)
    cspec.loader.exec_module(cp)
    if cp.acn is not mod:
        raise SystemExit("the comparison did not load the mutated module")
    sys.argv = ["compare_port.py", fixture_dir, "--libm"]
    return cp.main()


def run_one(fixture_dir, label):
    r = subprocess.run([sys.executable, __file__, fixture_dir, "--one", label], capture_output=True, text=True)
    diff = [ln.split(":")[0][len("RESULT "):] for ln in r.stdout.splitlines() if ln.startswith("RESULT ") and ": DIFF" in ln]
    judged = "pytest" if len(MUTANTS[label]) > 3 else "oracle comparison"
    done = "ALL BITWISE" in r.stdout or "NOT ALL BITWISE" in r.stdout or judged == "pytest"
    if r.returncode == 4 and done:
        verdict = f"CAUGHT ({len(diff)} fixtures differ: {diff})" if judged != "pytest" else "CAUGHT (the test fails)"
    elif r.returncode == 0 and done:
        verdict = "NOT CAUGHT"
    else:
        verdict = f"CRASH (exit {r.returncode}): {(r.stderr or r.stdout).strip().splitlines()[-1:]}"
    return label, judged, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--one")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.one:
        return child(a.fixture_dir, a.one)
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda lb: run_one(a.fixture_dir, lb), MUTANTS))
    for label, judged, verdict in res:
        print(f"RESULT mutant-sweep {label} [{MUTANTS[label][0]}] by the {judged}: {verdict}")
    n = {k: sum(v.startswith(k) for _, _, v in res) for k in ("CAUGHT", "NOT CAUGHT", "CRASH")}
    print(f"RESULT mutant-sweep: {len(res)} one-site mutants: {n['CAUGHT']} caught, {n['NOT CAUGHT']} not caught, "
          f"{n['CRASH']} crashed")
    return 1 if n["CRASH"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
