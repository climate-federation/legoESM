"""JAX port (radiation/icon_kinne_aerosol.py) in its hard limit vs the banked compiled ICON results.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANK_DIR [--mutant NAME | --mutants]

Every kernel case of the bank, every date: the port (``ICON_KINNE_HARD_LIMIT``: all smoothing
widths 0) is called with the oracle's own inputs
(``in_zf``, ``in_dz``, ICON's tables ``out_tab_*`` after its reader ran, ``out_dz_clim``, the
banked month slots and weights) and its four results are compared with ``out_tau_sw``,
``out_piz_sw``, ``out_cg_sw``, ``out_tau_lw`` on the columns ``jcs..jce`` of each block.

BITWISE = same shape, dtype and bytes.  Only in ``cg_sw`` of ``nan_piz0`` a NaN of the
oracle is matched by a NaN at the same place (payload not compared); a NaN anywhere else
is a difference (vote 6 B10).  The jitted port runs on every date and the un-jitted one on
the first date of each case (B14).  The three weights-only cases are listed as NOT COMPARED:
``calculate_time_interpolation_weights`` has no port, its results are arguments of the kernel (RULES.md K13).

--mutant NAME  the same comparison on the port's source with ONE replacement (MUTANTS);
               exit 4 when the bank sees it.
--mutants      every mutant; exit 0 only if each is seen, or not seen, as recorded in MUTANTS.
Exit status: 0 all bitwise, 4 a difference, 2 the bank or a mutant is not what is expected.
"""
import argparse
import functools
import importlib
import pathlib
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np

PORT = "legoesm.atmosphere.physics.radiation.icon_kinne_aerosol"
KERNEL_CASES = ("clim", "transient", "coupler", "subrange", "bands53", "blocks", "short", "nan_piz0", "ramps")
WEIGHT_CASES = ("tiw_gregorian", "tiw_365", "tiw_360")
RESULTS = ("tau_sw", "piz_sw", "cg_sw", "tau_lw")  # out_<name> in the bank, <name>_vr in the port
NAN_ALLOWED = {("nan_piz0", "cg_sw")}

# name: (text that occurs exactly once in the port's source, its replacement, the bank sees it)
MUTANTS = {
    "no_flip": ("zh_vr = zf[:, ::-1]", "zh_vr = zf", True),
    "no_half": ("jnp.trunc(height + 0.5)", "jnp.trunc(height)", True),
    "divide_by_dz_clim": ("zh_vr * rdz_clim ", "zh_vr / dz_clim ", True),
    "no_max": ("jnp.where(nearest > 1.0, nearest, 1.0)", "nearest", True),
    "no_zero_above_table": ("return jnp.where(inside, value, 0.0)", "return value", True),
    "fine_profile_from_coarse": ("layer_weight(tables.z_km_aer_f_mo)",
                                 "layer_weight(tables.z_km_aer_c_mo)", True),
    "month1_twice": ("jnp.where(month2 < 0, n_month, month2)",
                     "jnp.where(month1 < 0, n_month, month1)", True),
    "months_swapped": ("weight1 * x1 + weight2 * x2", "weight1 * x2 + weight2 * x1", True),
    "sum_from_top": ("(profile.T, dz_vr.T))", "(profile.T, dz_vr.T), reverse=True)", True),
    "lt_zero": ("zq_int <= 0.0, 1.0", "zq_int < 0.0, 1.0", True),
    "divide_first": ("return amount / divisor", "return dz_vr * (profile / divisor)", True),
    "lw_product_order": ("zq_aod_c[:, :, None] * zs_i[:, None, :] * aod_lw[:, None, :]",
                         "zq_aod_c[:, :, None] * (zs_i[:, None, :] * aod_lw[:, None, :])", True),
    "piz_zero_tau": ("/ den, 1.0)", "/ den, 0.0)", True),
    "cg_one_division": ("scattering_asy / piz / den", "scattering_asy / (piz * den)", True),
    # Equivalent for every input: MAX(., 1) hides the difference (RULES.md K2).
    "floor_for_trunc": ("jnp.trunc(height + 0.5)", "jnp.floor(height + 0.5)", False),
}


def refuse(message):
    """The bank or a mutant is not what is expected: exit status 2."""
    print(f"REFUSED: {message}", file=sys.stderr)
    raise SystemExit(2)


def load_port(mutant=None):
    port = importlib.import_module(PORT)
    if mutant is None:
        return port
    old, new, _ = MUTANTS[mutant]
    source = pathlib.Path(port.__file__).read_text()
    if source.count(old) != 1:
        refuse(f"mutant {mutant}: {old!r} occurs {source.count(old)} times in the port, not once")
    module = types.ModuleType(f"icon_kinne_aerosol_mutant_{mutant}")
    exec(compile(source.replace(old, new), f"<mutant {mutant}>", "exec"), module.__dict__)
    return module


def load_bank(directory):
    found = sorted(p.stem for p in directory.glob("*.npz"))
    if found != sorted(KERNEL_CASES + WEIGHT_CASES):
        refuse(f"bank {directory} holds {found}, expected {sorted(KERNEL_CASES + WEIGHT_CASES)}")
    bank = {}
    for name in KERNEL_CASES:
        with np.load(directory / f"{name}.npz") as z:
            bank[name] = dict(z)
        check_case(name, bank[name])
    return bank


def check_case(name, z):
    """Facts the comparison rests on: at least one active column per block, ICON's reciprocal
    ``rdz_clim`` is the ``1/dz_clim`` the port forms (K3), ICON's NaN sit exactly at piz = 0, tau /= 0."""
    if not (int(z["set_nblks"]) > 0 and float(z["out_dz_clim"]) > 0.0):
        refuse(f"{name}: {z['set_nblks']} blocks, dz_clim {z['out_dz_clim']}")
    per_block, rest = divmod(z["in_zf"].shape[0], int(z["set_nblks"]))
    if rest or not 1 <= int(z["set_jcs"]) <= int(z["set_jce"]) <= per_block:
        refuse(f"{name}: columns {z['set_jcs']}..{z['set_jce']} of blocks of {per_block} (rest {rest})")
    if 1.0 / float(z["out_dz_clim"]) != float(z["out_rdz_clim"]):
        refuse(f"{name}: 1/dz_clim is not ICON's rdz_clim")
    for result in RESULTS:
        expected = np.zeros(z[f"out_{result}"].shape, bool)
        if (name, result) in NAN_ALLOWED:
            expected = (z["out_tau_sw"] != 0.0) & (z["out_piz_sw"] == 0.0)
        if not np.array_equal(np.isnan(z[f"out_{result}"]), expected):
            refuse(f"{name}: NaN of the oracle in {result} where none is expected, or missing")


def active_columns(z):
    """Columns the kernel was asked to fill: ``jcs..jce`` (1-based) of each block."""
    ncol = z["in_zf"].shape[0]
    in_block = np.arange(ncol) % (ncol // int(z["set_nblks"]))
    return (in_block >= int(z["set_jcs"]) - 1) & (in_block <= int(z["set_jce"]) - 1)


def run_port(port, z, dates, *, jit=True, widths=None):
    """The port's results on ``dates`` of one case: ``{name: (len(dates), ncol, klev, band)}``.
    ``widths``: the smoothing widths, by default all 0 (ICON's hard form)."""
    config = port.IconKinneConfig(**(port.ICON_KINNE_HARD_LIMIT if widths is None else widths))
    tables = port.IconKinneTables(*(jnp.asarray(z[f"out_tab_{f}"]) for f in port.IconKinneTables._fields))
    kernel = functools.partial(port.set_bc_aeropt_kinne, from_coupler=int(z["set_from_coupler"]) == 1,
                               config=config)
    if jit:
        kernel = jax.jit(kernel)
    first = int(z["out_state_month_beg"])  # ICON month slot of table position 0
    out = {name: [] for name in RESULTS}
    for d in dates:
        got = kernel(jnp.asarray(z["in_zf"]), jnp.asarray(z["in_dz"]), tables, float(z["out_dz_clim"]),
                     int(z["out_tiw_month1_index"][d]) - first, int(z["out_tiw_month2_index"][d]) - first,
                     float(z["out_tiw_weight1"][d]), float(z["out_tiw_weight2"][d]))
        for name in RESULTS:
            out[name].append(np.asarray(getattr(got, f"{name}_vr")))
    return {name: np.stack(values) for name, values in out.items()}


def differences(case, name, got, ref):
    """Boolean array, True where the port is not the oracle (see BITWISE above)."""
    if got.shape != ref.shape or got.dtype != ref.dtype:
        refuse(f"{case} {name}: port {got.dtype}{got.shape}, oracle {ref.dtype}{ref.shape}")
    same = np.ascontiguousarray(got).view(np.uint64) == np.ascontiguousarray(ref).view(np.uint64)
    if (case, name) in NAN_ALLOWED:
        same |= np.isnan(got) & np.isnan(ref)
    return ~same


def compare_case(port, case, z, *, eager, verbose=True):
    """Names of the results that differ in this case (the un-jitted run reported as ``<name> eager``)."""
    cols = active_columns(z)
    ndate = z["out_tau_sw"].shape[0]
    runs = [("", run_port(port, z, range(ndate)), slice(None))]
    if eager:
        runs.append((" eager", run_port(port, z, [0], jit=False), slice(0, 1)))
    bad = []
    for label, got, dates in runs:
        for name in RESULTS:
            g, r = got[name][:, cols], z[f"out_{name}"][dates][:, cols]
            diff = differences(case, name, g, r)
            nans = f", {int(np.isnan(r).sum())} NaN matched by position" if np.isnan(r).any() else ""
            if not diff.any():
                line = f"BITWISE ({r.size} elements{nans})"
            else:
                bad.append(name + label)
                where = tuple(int(i) for i in np.argwhere(diff)[0])
                with np.errstate(invalid="ignore"):
                    delta = np.abs(g - r)[diff]
                finite = delta[np.isfinite(delta)]
                gap = finite.max() if finite.size else float("nan")
                line = (f"DIFFER in {int(diff.sum())} of {r.size} elements, max abs difference {gap:.3e}, "
                        f"first at (date, active column, reversed level, band) = {where}: "
                        f"port {g[where]!r} oracle {r[where]!r}")
            if verbose:
                print(f"RESULT {case} {name}{label}: {line}")
    return bad


def compare_bank(port, bank, *, eager, verbose=True):
    """``{case: [differing results]}`` over the kernel cases, and the number of elements compared."""
    bad = {case: compare_case(port, case, z, eager=eager, verbose=verbose) for case, z in bank.items()}
    size = sum(z[f"out_{name}"][:, active_columns(z)].size for z in bank.values() for name in RESULTS)
    return bad, size


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bank", type=pathlib.Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mutant", choices=sorted(MUTANTS))
    group.add_argument("--mutants", action="store_true")
    args = parser.parse_args()
    if not jax.config.read("jax_enable_x64"):
        refuse("JAX_ENABLE_X64=1 is required: the oracle is real(8)")
    bank = load_bank(args.bank)
    n_arrays = len(bank) * len(RESULTS)

    if args.mutants:
        unexpected = 0
        for name, (_, _, seen_expected) in MUTANTS.items():
            bad, _ = compare_bank(load_port(name), bank, eager=False, verbose=False)
            hit = {case: names for case, names in bad.items() if names}
            n_bad = sum(len(names) for names in hit.values())
            seen = bool(hit)
            unexpected += seen != seen_expected
            detail = "; ".join(f"{case}: {', '.join(names)}" for case, names in hit.items())
            print(f"RESULT mutant {name}: {'DETECTED' if seen else 'NOT DETECTED'} "
                  f"({n_arrays - n_bad}/{n_arrays} arrays bitwise)"
                  f"{'' if seen == seen_expected else ' UNEXPECTED'}{' - ' + detail if detail else ''}")
        n_seen = sum(seen for _, _, seen in MUTANTS.values())
        print(f"RESULT mutants: {len(MUTANTS)} one-site mutants, {n_seen} recorded as detected, "
              f"{len(MUTANTS) - n_seen} as not detected, {unexpected} unexpected outcomes")
        return 2 if unexpected else 0

    bad, size = compare_bank(load_port(args.mutant), bank, eager=args.mutant is None)
    n_bad = sum(len({name.split()[0] for name in names}) for names in bad.values())
    n_cases = sum(not names for names in bad.values())
    if args.mutant is None:
        for case in WEIGHT_CASES:
            print(f"RESULT {case}: NOT COMPARED (weights only; no port of the weights function)")
        print(f"RESULT hard port: {n_cases}/{len(bank)} kernel cases BITWISE "
              f"({n_arrays - n_bad}/{n_arrays} arrays, {size} elements, jitted on every date and "
              f"un-jitted on the first date of each case); {len(WEIGHT_CASES)} weights-only cases not compared")
    else:
        print(f"RESULT mutant {args.mutant}: {n_cases}/{len(bank)} kernel cases BITWISE "
              f"({n_arrays - n_bad}/{n_arrays} arrays)")
    return 4 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
