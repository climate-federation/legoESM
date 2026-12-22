"""Measure the host LWF bound inputs in existing short CPU pytest fixtures.

Each sample is a cell/subset pair at a bound call, so a cell can appear on
multiple timesteps or at multiple stages. Ratios use positive parents only.
Upper and lower magnitudes report ql - q and -ql on the respective violation
masks in kg/kg. The reporting threshold only adds counts. For nonpositive
parents, "advection" marks q <= 0 on entry to the fixer and "fixer_ordering"
marks a positive parent on entry. Run the SPMD fixtures separately with two
CPU devices and assemble batches with --merge.
"""
import argparse
from collections import Counter
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import subprocess
from threading import Lock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics.config import SeifertBehengConfig
from legoesm.core import conservation
from legoesm.core.tracers import PARTICLE_LIQUID_PARENTS, option_tracer_slots

ROOT = Path(__file__).resolve().parents[4]
BANK = Path(__file__).resolve().parents[1] / "banked"
HYDRO = "tests/unit/test_icon_cloudice2mom_tracer.py"
PLANE = "tests/unit/test_plane_radiation_microphysics.py"
REPORT_THRESHOLD_KG_KG = 1e-12
PARENT_BEFORE = ContextVar("parent_before", default=None)
SB = "seifert_beheng-icon_2mom"
LWF = f"{SB}-True"
CASES = {
    **{f"les-{name}": f"tests/unit/test_stratocumulus_les_case_selector.py::"
       f"test_les_option_dispatch_and_transport[{SB}-16-True-run_{name}_les]"
       for name in ("bomex", "dycoms", "rico")},
    **{f"plane-{name}": f"{PLANE}::test_plane_option_tracers_from_public_case_configs[{LWF}-{name}]"
       for name in ("rcemip", "gate", "lba")},
    "plane-column": f"{PLANE}::test_plane_option_microphysics_column_water[{LWF}-False]",
    "mpi-rcemip-single-rank": f"{PLANE}::test_mpi_rcemip_public_option_dispatch[{SB}-16-True]",
    "pseudo-incompressible": "tests/unit/test_pseudo_incompressible_moist.py::"
    f"test_option_tracers_transport_and_close_column_water[{SB}-16-True]",
    "spectral-les": "tests/unit/test_spectral_les_moist.py::"
    f"test_option_microphysics_closes_les_column_water[{LWF}]",
    "mpas-nh": "tests/unit/test_mpas_nh_radiation_microphysics.py::"
    f"test_mpas_nh_rcemip_public_dispatch_and_transport[{SB}-16-True]",
    "mpas-pe": f"{HYDRO}::test_mpas_pe_seifert_beheng_dispatch_and_restart[icon_2mom-True]",
    "borrow-control": f"{HYDRO}::test_particle_liquid_is_bounded_after_parent_borrow",
    "scm": f"{HYDRO}::test_scm_public_option_dispatch_and_subsidence[{LWF}]",
    **{f"spectral-{view}-{coord}": f"{HYDRO}::test_spectral_pe_option_run_and_restart[{LWF}-{view}-{coord}]"
       for view in ("grid", "columns") for coord in ("sigma", "hybrid")},
    **{f"gridpoint-{grid}": f"{HYDRO}::test_gridpoint_option_column_closure[{grid}-sigma-{LWF}]"
       for grid in ("cubed_sphere", "latlon")},
    **{name: f"{HYDRO}::test_remaining_option_lanes[{name}-{LWF}]" for name in (
        "fv3-closed", "fv3-column", "sb81-column", "as83-column", "per-step", "compiled",
        "per-step-hybrid", "compiled-hybrid", "spmd-step-hybrid", "spmd-compiled-hybrid")},
    "fv3-guard-control": "tests/atmosphere/hydrostatic/unit/test_fv3_duo_column.py::"
    "test_column_positivity_bounds_nonnegative_particle_liquid",
    "aimip-latlon": f"tests/unit/test_era5_latlon_carry.py::test_aimip_latlon_option_segment[{LWF}]",
}

NO_SHORT_FIXTURE = {
    "standalone-named-global-water-rescale": "Standalone fixer tests carry no LWF.",
    "mpas-pe-mpi": "No existing short LWF evolution fixture.",
    "latlon-mpi": "Existing LWF fixtures cover checkpoint I/O only.",
}


class Probe:
    def __init__(self, output):
        self.output = output
        self.case = None
        self.results = {}
        self.lock = Lock()

    def observe(self, ql, q, q_before):
        ql, q, q_before = np.asarray(ql), np.asarray(q), np.asarray(q_before)
        upper, lower = ql > np.maximum(q, 0), ql < 0
        invalid = upper | lower
        positive = q > 0
        values = zip(q[invalid].tolist(), ql[invalid].tolist(), strict=True)
        nonpositive = invalid & ~positive
        before_nonpositive = q_before <= 0
        upper_excess = ql[upper] - q[upper]
        lower_excess = -ql[lower]
        with self.lock:
            cells = self.results[self.case]
            cells["samples"] += int(q.size)
            cells["violations"] += int(np.count_nonzero(invalid))
            cells["nonpositive_parent_violations"] += int(np.count_nonzero(nonpositive))
            cells["already_nonpositive"] += int(np.count_nonzero(nonpositive & before_nonpositive))
            cells["made_nonpositive_by_fixer"] += int(np.count_nonzero(nonpositive & ~before_nonpositive))
            cells["nonpositive_parent_states"].update(zip(
                q_before[nonpositive].tolist(), q[nonpositive].tolist(),
                ql[nonpositive].tolist(), strict=True))
            for side, excess in (("upper", upper_excess), ("lower", lower_excess)):
                magnitude = f"max_{side}_kg_kg"
                cells[magnitude] = max(cells[magnitude], np.max(excess, initial=0.0))
                cells[f"{side}_above_reporting_threshold"] += int(
                    np.count_nonzero(excess > REPORT_THRESHOLD_KG_KG))
            cells["max_upper_ratio"] = max(
                cells["max_upper_ratio"], np.max((ql[upper & positive] - q[upper & positive])
                                                 / q[upper & positive], initial=0.0))
            cells["max_lower_ratio"] = max(
                cells["max_lower_ratio"], np.max(-ql[lower & positive] / q[lower & positive], initial=0.0))
            cells["violating_states"].update(values)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item):
        lane = next(name for name, node in CASES.items() if node == item.nodeid)
        self.case = lane
        self.results[lane] = dict(samples=0, violations=0, nonpositive_parent_violations=0,
                                  already_nonpositive=0, made_nonpositive_by_fixer=0,
                                  nonpositive_parent_states=Counter(),
                                  max_upper_ratio=0.0, max_lower_ratio=0.0,
                                  max_upper_kg_kg=0.0, max_lower_kg_kg=0.0,
                                  upper_above_reporting_threshold=0, lower_above_reporting_threshold=0,
                                  violating_states=set())
        result = yield
        jax.effects_barrier()
        self.write()
        return result

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.results[self.case]["pytest"] = report.outcome


    def write(self):
        results = {}
        for lane, cells in self.results.items():
            path = ROOT / CASES[lane].split("::")[0]
            results[lane] = cells | {
                "input": CASES[lane],
                "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "fraction": cells["violations"] / cells["samples"] if cells["samples"] else None,
                "violating_states": sorted(cells["violating_states"]),
                "nonpositive_parent_states": [
                    {"q_before": before, "q": q, "ql": ql, "count": count,
                     "origin": "advection" if before <= 0 else "fixer_ordering"}
                    for (before, q, ql), count in sorted(cells["nonpositive_parent_states"].items())
                ],
            }
        data = {
            "worktree_base_sha": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "flags": {key: os.environ.get(key) for key in ("JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_FLAGS")},
            "devices": int(jax.device_count()),
            "no_short_fixture": NO_SHORT_FIXTURE,
            "lanes": results,
        }
        scratch = self.output.with_suffix(".tmp")
        scratch.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        scratch.replace(self.output)


def add_bound_gaps(lanes):
    width_rel = SeifertBehengConfig().icon_2mom_lwf_bound_width_rel
    for cells in lanes.values():
        # In-range inputs are the exact identity in both modes.
        states = np.asarray(cells["violating_states"], dtype=np.float64).reshape(-1, 2)
        q, ql = jnp.asarray(states.T)
        smooth = conservation.bound_particle_liquid({"q_g": q, "qgl": ql}, width_rel=width_rel)
        hard = jnp.clip(ql, 0.0, jnp.maximum(q, 0.0))
        cells["max_abs_gap_vs_hard"] = float(np.max(np.abs(smooth["qgl"] - hard), initial=0.0))


def merge_runs(paths):
    batches = [json.loads(path.read_text()) for path in paths]
    shas = {batch["worktree_base_sha"] for batch in batches}
    if len(shas) != 1:
        raise ValueError("probe batches use different worktree bases")
    lanes = {}
    for batch in batches:
        for lane, cells in batch["lanes"].items():
            if lane in lanes:
                raise ValueError(f"duplicate probe lane {lane}")
            lanes[lane] = cells | {"flags": batch["flags"], "devices": batch["devices"]}
    if lanes.keys() != CASES.keys():
        raise ValueError(f"missing probe lanes: {sorted(CASES.keys() - lanes.keys())}")
    if incomplete := [lane for lane, cells in lanes.items() if cells.get("pytest") != "passed"]:
        raise ValueError(f"probe fixtures did not pass: {incomplete}")
    add_bound_gaps(lanes)
    return {
        "worktree_base_sha": shas.pop(),
        "width_rel": SeifertBehengConfig().icon_2mom_lwf_bound_width_rel,
        "reporting_threshold_kg_kg": REPORT_THRESHOLD_KG_KG,
        "no_short_fixture": NO_SHORT_FIXTURE,
        "lanes": lanes,
    }


def track_parent_before(fixer, inputs):
    """Pass the exact pre-fixer arrays to the bound callback in the same trace."""
    @wraps(fixer)
    def tracked(*args, **kwargs):
        token = PARENT_BEFORE.set(inputs(*args, **kwargs))
        try:
            return fixer(*args, **kwargs)
        finally:
            PARENT_BEFORE.reset(token)

    return tracked


def install_probe(probe, patch):
    # Install shared entry hooks before importing the lanes that bind them.
    for name in ("apply_water_positivity", "energy_consistent_water_floor", "fix_total_water"):
        patch.setattr(conservation, name, track_parent_before(
            getattr(conservation, name),
            lambda tracers, *args, **kwargs: (
                PARENT_BEFORE.get() if PARENT_BEFORE.get() is not None else tracers)))

    bound = conservation._bound_liquid
    named = conservation.bound_particle_liquid
    packed = conservation.bound_packed_particle_liquid

    def observe(ql, q, parent):
        before = PARENT_BEFORE.get()
        if before is None or parent not in before:
            raise RuntimeError(f"probe is missing the pre-fixer input for {parent}")
        before = before[parent]
        jax.debug.callback(probe.observe, ql, q, before.data if hasattr(before, "replace") else before)

    parents_at_bound = ContextVar("parents_at_bound")

    def observed_bound(ql, q, width_rel):
        observe(ql, q, next(parents_at_bound.get()))
        return bound(ql, q, width_rel)

    def observe_each(tracers, bound_fn, *args, **kwargs):
        # The production helpers both visit live pairs in this order.
        token = parents_at_bound.set(iter(
            parent for liquid, parent in PARTICLE_LIQUID_PARENTS if liquid in tracers))
        try:
            return bound_fn(*args, **kwargs)
        finally:
            parents_at_bound.reset(token)

    patch.setattr(conservation, "_bound_liquid", observed_bound)

    def named_bound(tracers, *, width_rel):
        live = {liquid for liquid, parent in PARTICLE_LIQUID_PARENTS
                if tracers.get(liquid) is not None and tracers.get(parent) is not None}
        return observe_each(live, named, tracers, width_rel=width_rel)

    def packed_bound(tracers, slots, *, width_rel):
        return observe_each(slots, packed, tracers, slots, width_rel=width_rel)

    patch.setattr(conservation, "bound_particle_liquid", named_bound)
    patch.setattr(conservation, "bound_packed_particle_liquid", packed_bound)

    from legoesm.atmosphere.dynamics.gcm import spectral_pe
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.les import spectral_les_moist
    from legoesm.driver import compiled_segments

    def les_inputs(tracers, *args, microphysics_config=None, **kwargs):
        slots = {} if microphysics_config is None else option_tracer_slots(microphysics_config)
        return {parent: tracers[..., 5 if parent == "q_g" else slots[parent]]
                for liquid, parent in PARTICLE_LIQUID_PARENTS if liquid in slots}

    def fv3_inputs(model, st, q):
        ci = slice(model.ng, model.ng + model.n)
        parents = {parent for _, parent in PARTICLE_LIQUID_PARENTS}
        return {name: q[i][:, ci, ci, :] for i, name in enumerate(model.tracer_names)
                if name in parents}

    # Spectral PE may already be loaded through atmosphere package imports.
    patch.setattr(spectral_pe, "apply_water_positivity", conservation.apply_water_positivity)
    patch.setattr(spectral_les_moist, "conserving_positive", track_parent_before(
        spectral_les_moist.conserving_positive, les_inputs))
    patch.setattr(FV3DuoColumnModel, "_positivity", track_parent_before(
        FV3DuoColumnModel._positivity, fv3_inputs))
    patch.setattr(compiled_segments, "replace_moist_with_mass", track_parent_before(
        compiled_segments.replace_moist_with_mass, lambda raw, *a, **k: raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lanes", nargs="*", metavar="lane",
                        help=", ".join(CASES))
    parser.add_argument("--merge", type=Path, nargs="+", help="assemble batch outputs")
    parser.add_argument("--output", type=Path, default=BANK / "lwf_bound_violations.json")
    args = parser.parse_args()
    if not jax.config.jax_enable_x64 or jax.default_backend() != "cpu":
        parser.error("run with JAX_PLATFORMS=cpu JAX_ENABLE_X64=1")
    if args.merge:
        data = merge_runs(args.merge)
        args.output.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0
    lanes = args.lanes or tuple(CASES)
    if unknown := set(lanes) - CASES.keys():
        parser.error(f"unknown lanes: {sorted(unknown)}")
    probe = Probe(args.output)
    with pytest.MonkeyPatch.context() as patch:
        install_probe(probe, patch)
        code = pytest.main(["-q", "-p", "no:cacheprovider", *(CASES[lane] for lane in lanes)], plugins=[probe])
    probe.write()
    data = json.loads(args.output.read_text())
    add_bound_gaps(data["lanes"])
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
