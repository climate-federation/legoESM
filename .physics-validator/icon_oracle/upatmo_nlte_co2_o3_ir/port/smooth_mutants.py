"""Can the tests of the smooth default fail?  One planted fault of the port at a time, in memory.

    JAX_ENABLE_X64=1 python smooth_mutants.py               # from the root of the repository, about 10 minutes

Each fault replaces one text of radiation/icon_upatmo_nlte.py in its own process; every test named with it (of
tests/atmosphere/test_icon_upatmo_nlte_smooth.py) must then fail at an assertion, not by a crash, and all of them pass
without a fault.  Other tests may notice a fault too, they are not run.  The gap table is
measured in another process, which would not see the fault: here it is compared directly, for a port with other widths.
Printed with each fault, to be read: the assertion at which each test stopped (any assertion counts as noticed).
Exit status 0 only if every fault is seen.  Decisive lines start with RESULT.
"""
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
TESTS = "tests/atmosphere/test_icon_upatmo_nlte_smooth.py"
GRAD, ENDS, FINITE, JUMP = ("test_gradient_through_each_switch_at_the_default",
                            "test_gradient_at_both_ends_of_the_near_infrared_range",
                            "test_gradients_are_finite_on_every_banked_case", "test_no_jump_where_icon_has_one")
FORMULA, WHOLE = "test_the_change_of_formula_is_continuous", "test_gradient_of_a_whole_column"
WEIGHT, ZERO = "test_fade_in_weight", "test_no_ozone_beside_the_model_top_leaves_the_gradient_finite"
DARK = "test_no_co2_where_only_sunlit_columns_use_it_leaves_the_gradient_finite"
# name -> (text that occurs once, its replacement, tests that must fail)
MUTANTS = {
    "MIN and MAX hard": ("    if width == 0:\n        return fmax_gf10", "    if True:\n        return fmax_gf10", [
        f"{GRAD}[far-infrared start]", f"{GRAD}[far-infrared full]", f"{GRAD}[near-infrared start]",
        f"{GRAD}[near-infrared full]", f"{WEIGHT}[far infrared]", f"{WEIGHT}[near infrared]"]),
    "near-infrared range ends hard": ("if (w := config.nir_end_width) == 0:", "if True:", [
        f"{GRAD}[near-infrared end]", f"{ENDS}[0-1.995]", f"{ENDS}[1-14.005]", f"{JUMP}[near-infrared end-14.0]"]),
    "its lower end hard": ("(1.0 - step_rel(_X_NIR_START - x, 1.0, w))", "(x >= _X_NIR_START)", [f"{ENDS}[0-1.995]"]),
    "model top hard": ("~short if config.top_width == 0 else", "~short if True else", [
        f"{GRAD}[model top]", f"{JUMP}[model top-16.5]"]),
    "day / night hard": ("cos_zenith > 0.0 if w == 0 else", "cos_zenith > 0.0 if True else", [
        f"{GRAD}[cosine]", f"{JUMP}[cosine-0.0]", "test_a_given_mask_switches_hard"]),
    "a given mask smooth in the cosine": ("    if sunlit is None:\n", (
        "    if sunlit is not None:\n        sunlit = sunlit * step_rel(cos_zenith, 1.0, config.cos_zenith_width)\n"
        "    if sunlit is None:\n"), ["test_a_given_mask_switches_hard"]),
    "plain logarithm of the gases": ("return jnp.where(v == 0.0, -jnp.inf, _log(jnp.where(v == 0.0, 1.0, v)))", "return _log(v)", [
        f"{FINITE}[heat_gas-float64]", f"{FINITE}[heat_gas-float32]"]),
    "O3 taken at levels that do not use it": ("intp_lin(matrix_grid[:_N_O3], x,", "intp_lin(matrix_grid, x,", [
        f"{FINITE}[heat_gas-float64]", f"{FINITE}[heat_gas-float32]"]),
    "infinite value kept beyond the ends": ("jnp.where(outside, 0.0, yn[k - 1]), jnp.where(outside, 0.0, yn[k])", "yn[k - 1], yn[k]", [
        f"{ZERO}[float64]", f"{ZERO}[float32]"]),
    "CO2 of a dark column kept": ("jnp.where(sunlit > 0, logco2, 0.0)", "logco2", [f"{DARK}[float64]", f"{DARK}[float32]"]),
    "no derivative of the weights": ("return positive_part_rel(min_rel(ratio, jnp.ones_like(ratio), width), 1.0, width)",
                                     "return jax.lax.stop_gradient(positive_part_rel(min_rel(ratio, jnp.ones_like(ratio), width), 1.0, width))", [
        f"{GRAD}[far-infrared start]", f"{GRAD}[far-infrared full]", f"{GRAD}[near-infrared start]", f"{GRAD}[near-infrared full]"]),
    "no derivative of the end of the range": ("return if_(inside, intp_lin", "return if_(jax.lax.stop_gradient(inside), intp_lin", [
        f"{GRAD}[near-infrared end]", f"{ENDS}[0-1.995]", f"{ENDS}[1-14.005]"]),
    "no derivative of the model top's weight": ("if_(own, logco2col[-1]", "if_(jax.lax.stop_gradient(own), logco2col[-1]", [
        f"{GRAD}[model top]"]),
    "no derivative of the day / night weight": ("else step_rel(cos_zenith, 1.0, w)", "else jax.lax.stop_gradient(step_rel(cos_zenith, 1.0, w))", [
        f"{GRAD}[cosine]"]),
    "a double-precision number": ("    logt, logco2, logco2col = _log(t)", "    logt, logco2, logco2col = jnp.float64(1.0) * _log(t)", [
        f"{FINITE}[heat_deep-float32]"]),
    "single precision with half the digits": ("    dt = x.dtype\n    logt", (
        "    dt = x.dtype\n    x = x.astype(jnp.float16).astype(dt) if dt == jnp.float32 else x\n    logt"), [
        "test_float32_result_is_near_float64[heat_deep]"]),
    "widths not checked": ("        if width > largest:", "        if False:", [
        "test_illegal_widths_are_refused[limiter_rel_width-1.5]", "test_illegal_widths_are_refused[top_width-0.26]"]),
    "recurrence from another level": ("nlte_recurrence(c.al, h_matrix[-1],", "nlte_recurrence(c.al, h_matrix[-2],", [
        f"{FORMULA}[12.5-default]", f"{FORMULA}[12.5-hard]"]),
    "flux to space 0.1 % off": ("nlte_escape(flux, x, t, am, o2, o, co2, n2))))", "nlte_escape(1.001 * flux, x, t, am, o2, o, co2, n2))))", [
        f"{FORMULA}[16.5-default]", f"{FORMULA}[16.5-hard]"]),
    "offline ignored": ("jnp.ones_like(weight) if offline else", "jnp.ones_like(weight) if False else", [
        "test_long_wave_factor_stays_between_0_and_1[heat_deep]"]),
    "Einstein coefficient 1e-9 off": ("_EINSTEIN_A10 = 1.5988 ", "_EINSTEIN_A10 = 1.5988000016 ", [
        "test_hard_limit_as_shipped_is_icon_to_rounding[heat_deep]", "test_hard_limit_as_shipped_is_icon_to_rounding[recurrence]",
        "test_hard_limit_as_shipped_is_icon_to_rounding[escape]"]),
    "jit computes something else": ("    _validate_config(config)\n    if sunlit is None:", (
        "    _validate_config(config)\n    temp = temp * 1.000001 if isinstance(temp, jax.core.Tracer) else temp\n"
        "    if sunlit is None:"), ["test_jit_equals_eager_at_the_default"]),
    "another default": ("cos_zenith_width: float = 1.0e-3", "cos_zenith_width: float = 1.1e-3", [
        "test_default_widths_are_the_recorded_ones"]),
    "derivative of the escape formula": ("(flux - _exp(_CO2_PLANCK_K / t))", "(flux - _exp(_CO2_PLANCK_K / jax.lax.stop_gradient(t)))", [
        f"{WHOLE}[0]", f"{WHOLE}[7]"]),
}
GAP_TABLE = "gap table"
WIDER = {"limiter_rel_width: float = 0.01": "0.011", "nir_end_width: float = 0.01": "0.011", "top_width: float = 0.01": "0.011",
         "cos_zenith_width: float = 1.0e-3": "1.1e-3"}


def child(name):
    import pytest
    from legoesm.atmosphere.physics.radiation import icon_upatmo_nlte as nlte
    if name in MUTANTS:
        old, new, _ = MUTANTS[name]
        src = pathlib.Path(nlte.__file__).read_text()
        if src.count(old) != 1:
            raise SystemExit(f"{name}: {src.count(old)} sites")
        exec(compile(src.replace(old, new), nlte.__file__, "exec"), nlte.__dict__)
        chosen = MUTANTS[name][2]
    else:
        chosen = sorted({t for m in MUTANTS.values() for t in m[2]})        # no fault: all of them
    return pytest.main(["-q", "-p", "no:cacheprovider", "--tb=line", "-rA", *(f"{TESTS}::{t}" for t in chosen)])


def gap_table():
    """Every width one tenth larger: the recorded gap of heat_bands must notice each of them."""
    spec = importlib.util.spec_from_file_location("nlte_smooth_gaps", HERE / "smooth_gaps.py")
    sg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sg)
    recorded = json.loads(pathlib.Path("tests/atmosphere/icon_upatmo_nlte_smooth_gaps.json").read_text())
    ok = True
    for old, width in {"": "", **WIDER}.items():
        sg.cp.MUTANTS["wider"] = (old, old.rsplit("=", 1)[0] + "= " + width)
        port = sg.cp.load_port("wider" if old else None)
        moved = []
        for arm, config in sg.arms(port).items():
            got, want = (t.get("phnlte", {}) for t in (sg.case_gaps(port, HERE.parent / "banked", "heat_bands", config),
                                                       recorded[arm]["heat_bands"]))
            if got.keys() != want.keys() or any(abs(got[i] - want[i]) > 1e-6 * want[i] + 1e-12 for i in want):
                moved.append(arm)
        expected = sorted([old.split(":")[0], "all_default"]) if old else []
        ok &= sorted(moved) == expected
        print(f"RESULT gap table, {old.split(':')[0] or 'no fault'}: moved {moved or 'nowhere'}", flush=True)
    return 0 if ok else 1


def main():
    ok = True
    everything = {t for m in MUTANTS.values() for t in m[2]}
    source = pathlib.Path(TESTS).read_text().splitlines()
    names = ["no fault", *MUTANTS]
    with ThreadPoolExecutor(4) as pool:
        runs = pool.map(lambda name: subprocess.run([sys.executable, __file__, name], capture_output=True, text=True), names)
    for name, r in zip(names, runs):
        failed = {m[1] for m in re.finditer(r"^FAILED \S+::(.+?)(?: - .*)?$", r.stdout, re.M)}
        passed = {m[1] for m in re.finditer(r"^PASSED \S+::(.+?)$", r.stdout, re.M)}
        want = (0, set(), everything) if name == "no fault" else (1, set(MUTANTS[name][2]), set())
        stops = re.findall(r"^(\S+\.py):(\d+): (.*)$", r.stdout, re.M)
        good = (r.returncode, failed, passed) == want and bool(stops) == bool(failed) and all(
            text.startswith(("AssertionError", "assert ", "Failed: DID NOT RAISE")) for _, _, text in stops)
        ok &= good
        print(f"RESULT {name}: {len(failed)} failed, {len(passed)} passed" + ("" if good else f"  NOT AS EXPECTED, passed {sorted(passed)}"),
              flush=True)
        for path, n, text in sorted(set(stops)):
            where = source[int(n) - 1].strip() if path.endswith(TESTS) else ""
            print(f"  stopped at {pathlib.Path(path).name}:{n} {where} | {text[:90]}")
        if not (failed or passed):
            print(r.stdout[-2000:], r.stderr[-2000:])
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")     # as the table
    ok &= subprocess.run([sys.executable, __file__, GAP_TABLE], env=env).returncode == 0
    print(f"RESULT {'every fault is noticed' if ok else 'NOT ALL AS EXPECTED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(main())
    sys.exit(gap_table() if sys.argv[1] == GAP_TABLE else child(sys.argv[1]))
