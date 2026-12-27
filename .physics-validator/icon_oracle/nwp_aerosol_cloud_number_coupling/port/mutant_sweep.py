"""Which one-site changes of the ICON aerosol / cloud-number port do the banked fixtures and gaps catch?

    python mutant_sweep.py FIXTURE_DIR [--jobs N]          every mutant of MUTANTS, N at a time
    python mutant_sweep.py FIXTURE_DIR --one LABEL         (child) run one mutant

Each mutant replaces ONE source span of icon_aerosol_cloud_number.py (the span must occur exactly
once); the changed source is loaded in place of the module in a child process (no file is written),
and port/compare_port.py --libm runs on it.  CAUGHT = the comparison completed and is not bitwise
(exit 4); NOT CAUGHT = it is still bitwise on every fixture (exit 0): no banked fixture discriminates
that change, which RULES.md lists as UNCOVERED at value level.  A crash is reported as CRASH and
proves nothing.  Mutants with a "pytest" target are judged by that test instead (CAUGHT = it fails at the named assertion;
any other failure is a CRASH).
SITES (vote C16): each smoothed site of the default form put back to ICON's hard form, one at a time,
judged by the recorded gap table (smooth_gaps.py): CAUGHT = the table the mutant gives fails the test's
criterion (same non-zero columns, 1e-6 relative, 1e-12 absolute); the printed size is the largest change
of a recorded gap (relative to the array's largest value), i.e. what that one site does at the default.
Run under XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' and x64.
The script prints what happened; what it means is written in RULES.md."""
import argparse
import importlib.util
import json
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
    "reset_le": ("reset: nccn <= 2*eps for nccn < 2*eps", "~(nccn < c[\"sk_reset\"])", "~(nccn <= c[\"sk_reset\"])"),
    "floor_trunc": ("FLOOR taken as truncation", "return jnp.floor(x).astype(jnp.int32)", "return x.astype(jnp.int32)"),
    "tegen_z_lt": ("Tegen profile: z < z0 for z <= z0", "jnp.where(z <= z0,", "jnp.where(z < z0,"),
    "cams_lower_w": ("CAMS: updraft of the lower interface for the upper one",
                     "w[:, :nlev][sl]", "w[:, 1:][sl]"),
    "cams_species_order": ("CAMS: species summed 11..1 for 1..11",
                           "for j in range(_N_CAMS):", "for j in reversed(range(_N_CAMS)):"),
    "cams_maxval_range": ("CAMS: column maximum over the levels up to k_end only for all levels",
                          "_column_max(sw, qnc)", "_column_max(sw, qnc[:, :k_end])"),
    "cdnc_ratio_ge": ("inversion gate: pressure ratio >= 0.925 for > 0.925",
                      "sw.cgt(ratio > c", "sw.cgt(ratio >= c"),
    "cdnc_eis_ge": ("inversion gate: eis >= tune_sc_eis for >", "sw.cgt(eis > tune_sc_eis", "sw.cgt(eis >= tune_sc_eis"),
    "cdnc_kcinv_le": ("inversion gate: kc_inv <= nlev for kc_inv < nlev",
                      "and_(kc_inv < nlev - 1", "and_(kc_inv <= nlev - 1"),
    "cdnc_pinv_gt": ("stratocumulus factor: pres > pinv for pres >= pinv", "as_weight(pres >= p_inv", "as_weight(pres > p_inv"),
    "cdnc_bg_49": ("background number: 49e6 for 50e6", "_CDNC_NCN_BG = 50.0e6", "_CDNC_NCN_BG = 49.0e6"),
    "simple_fill": ("simple activation: cells outside the column range filled with -999 (not the caller's)",
                    "    return jnp.asarray(cloud_num).at[sl].set(sw.max(c[\"cloud_num_min\"], val))",
                    "    return jnp.full_like(cloud_num, -999.0).at[sl].set(sw.max(c[\"cloud_num_min\"], val))"),
    "simple_fill_pytest": ("the same change, judged by the port's own test of untouched cells",
                           "    return jnp.asarray(cloud_num).at[sl].set(sw.max(c[\"cloud_num_min\"], val))",
                           "    return jnp.full_like(cloud_num, -999.0).at[sl].set(sw.max(c[\"cloud_num_min\"], val))",
                           TEST + "::test_cells_icon_does_not_write_keep_the_callers_values", "AssertionError: simple"),
}
SITES = {
    "ln_ncn": ("lookup MAX(LOG(ncn), 0)", "return sw.pos(fmax_gf10(x, 0.0), x, spacing)", "return fmax_gf10(x, 0.0)"),
    "w_table_start": ("lookup MAX(wcb, x4(1))",
                      "return fmax_gf10(wcb, x0) if w == 0 else x0 + positive_part_rel(wcb - x0, spacing, w)",
                      "return fmax_gf10(wcb, x0)"),
    "cap": ("lookup MIN(nccn, ncn)", "nccn = sw.min(nccn, ncn)", "nccn = fmin_gf10(nccn, ncn)"),
    "reset": ("lookup IF (nccn < 2*eps) nccn = 0",
              "return if_(sw.cgt(~(nccn < c[\"sk_reset\"]), nccn, c[\"sk_reset\"]), nccn, 0.0)",
              "return jnp.where(nccn < c[\"sk_reset\"], 0.0, nccn)"),
    "simple_floor": ("simple activation MAX(cloud_num, 10e6)", "sw.max(c[\"cloud_num_min\"], val)",
                     "fmax_gf10(c[\"cloud_num_min\"], val)"),
    "cams_w_floor": ("CAMS MAX(w, 0.05)", "sw.max(c[\"cams_wcb_min\"],", "fmax_gf10(c[\"cams_wcb_min\"],"),
    "cams_qnc_floor": ("CAMS MAX(qnc, 10e6*rho)", "sw.max(qnc, c[\"cams_qnc_min\"] * rho)",
                       "fmax_gf10(qnc, c[\"cams_qnc_min\"] * rho)"),
    "cams_maxval": ("CAMS MAXVAL(qnc(i,:))", "_column_max(sw, qnc)", "jnp.max(qnc, axis=1)"),
    "gate_ratio": ("profile pres(kc_inv)/pres_sfc > 0.925",
                   "sw.cgt(ratio > c[\"cdnc_sigma_inv\"], ratio, c[\"cdnc_sigma_inv\"])", "ratio > c[\"cdnc_sigma_inv\"]"),
    "gate_eis": ("profile eis > tune_sc_eis", "sw.cgt(eis > tune_sc_eis, eis, tune_sc_eis)", "eis > tune_sc_eis"),
    "wfac_min": ("profile MIN(8, 0.8 pres_sfc/pres)", "sw.min(c[\"cdnc_wfac_max\"],", "fmin_gf10(c[\"cdnc_wfac_max\"],"),
    "wfac_max": ("profile MAX(1, ..)", "sw.max(1.0,", "fmax_gf10(1.0,"),
    "ncn_bg": ("profile MIN(cloud_num, 50e6)", "sw.min(c[\"cdnc_ncn_bg\"], cn)", "fmin_gf10(c[\"cdnc_ncn_bg\"], cn)"),
}
GAPS = Path(TEST).with_name("icon_aerosol_cloud_number_smooth_gaps.json")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def judge_gaps(sg, fixture_dir):
    """The mutant's all-default gaps against the recorded ones (criterion of icon_gaps.check)."""
    got, want = sg.measure(fixture_dir, ("all_default",))["all_default"], json.loads(GAPS.read_text())["all_default"]
    if set(got) != set(want):
        raise SystemExit("the gap table does not describe these fixtures")
    out, worst = [], (0.0, None)
    for name in want:
        for i in sorted(got[name].keys() | want[name].keys(), key=int):
            a, b = got[name].get(i, 0.0), want[name].get(i, 0.0)
            if (a > 0) != (b > 0) or abs(a - b) > 1e-12 + 1e-6 * b:
                out.append(name)
                worst = max(worst, (abs(a - b), f"{name} column {i}"), key=lambda t: t[0])
    fx = sorted(set(out))
    print(f"RESULT gap table: {'DIFFERS' if out else 'UNCHANGED'} in {len(out)} columns of {len(fx)} fixtures {fx}; "
          f"largest change {worst[0]:.3e} ({worst[1]})")
    return 4 if out else 0


def child(fixture_dir, label):
    what, old, new, *target = {**MUTANTS, **SITES}[label]
    spec = importlib.util.find_spec(MODULE)
    if HERE.parents[3] not in Path(spec.origin).resolve().parents:
        raise SystemExit(f"the port was found outside this worktree: {spec.origin}")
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
        rc = pytest.main(["-q", "-p", "no:cacheprovider", target[0]])
        return {0: 0, 1: 4}.get(int(rc), 9)        # 2..5: interrupted, internal or usage error, no test found
    script = _load("smooth_gaps" if label in SITES else "compare_port")
    if script.acn is not mod:
        raise SystemExit("the comparison did not load the mutated module")
    if label in SITES:
        return judge_gaps(script, fixture_dir)
    cp = script
    sys.argv = ["compare_port.py", fixture_dir, "--libm"]
    return cp.main()


def run_one(fixture_dir, label):
    r = subprocess.run([sys.executable, __file__, fixture_dir, "--one", label], capture_output=True, text=True)
    diff = [ln.split(":")[0][len("RESULT "):] for ln in r.stdout.splitlines() if ln.startswith("RESULT ") and ": DIFF" in ln]
    judged = ("recorded gap table" if label in SITES else "pytest" if len(MUTANTS[label]) > 3 else "oracle comparison")
    gap = [ln[len("RESULT gap table: "):] for ln in r.stdout.splitlines() if ln.startswith("RESULT gap table: ")]
    done = "ALL BITWISE" in r.stdout or bool(gap)
    if judged == "pytest":
        done = "1 passed" in r.stdout if r.returncode == 0 else MUTANTS[label][4] in r.stdout
    if r.returncode == 4 and done:
        verdict = "CAUGHT (" + (gap[0] if gap else "the test fails" if judged == "pytest"
                                else f"{len(diff)} fixtures differ: {diff}") + ")"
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
        res = list(ex.map(lambda lb: run_one(a.fixture_dir, lb), [*MUTANTS, *SITES]))
    for label, judged, verdict in res:
        print(f"RESULT mutant-sweep {label} [{ {**MUTANTS, **SITES}[label][0]}] by the {judged}: {verdict}")
    n = {k: sum(v.startswith(k) for _, _, v in res) for k in ("CAUGHT", "NOT CAUGHT", "CRASH")}
    print(f"RESULT mutant-sweep: {len(res)} one-site mutants: {n['CAUGHT']} caught, {n['NOT CAUGHT']} not caught, "
          f"{n['CRASH']} crashed")
    return 1 if n["CRASH"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
