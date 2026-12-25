"""RULE 5 gaps: what each smooth switch of microphysics/icon_aerosol_2d.py changes at its default width.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \\
        python smooth_gaps.py BANKED_DIR OUT.json

``bank``: every switch alone (the others hard), and all together (the default as a caller gets it), on the banked cases
it can act in:
|port - all-hard port| per column, in the unit of the output (optical depth, m/s, 1; dust emission in ug/m^2/s), of each
species of the drivers and of the outputs of the point routines named in :data:`OUTPUTS`.
``planted``: columns built so that one switch is at 10, 30, 50, 70, 90 % of the way through its band (:data:`POINTS`),
through the whole routine: the same difference, all switches smooth, divided by the all-hard value.
Only non-zero gaps are stored.

Refuses to write if the all-hard port, which runs with XLA's functions here, is not within 1e-12 of compiled ICON (it is
bitwise ICON with glibc's, compare_port.py); if a column is NaN in one of the two forms only; if the un-jitted port with
all switches smooth differs from the jitted one in any bit of any array the case has in the bank (NaN equal to NaN); or if
a planted gap does not come from its own switch alone.
Columns with a NaN input are left out (the default lets the NaN through, the test file has them).
"""
import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import jax
import numpy as np

_spec = importlib.util.spec_from_file_location("nwp_2d_aerosol_sources_gaps_compare_port",
                                               Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
ia, jnp = cp.port, cp.jnp

SPECIES = ("sea_salt", "organics", "black_carbon", "sulphate", "dust")
WIDTH = 0.01                                           # both width fields at the default
HARD_VS_ICON = 1e-12
DUST = ("soil_moisture", "dust_threshold", "snow", "transfer_coefficient")
SO4 = ("critical_level", "present_sulphate", "supersaturation", "nucleation")
ACT_IN = {"dust": DUST, "dust2d": (*DUST, "floor"), "so4": SO4, "anthro": (*SO4, "emission_cap", "floor"),
          "seas": ("floor",), "diffusion": ("diffusion",)}
CASES = ("dust_random", "dust_edges", "dust2d_random", "dust2d_edges", "so4_random", "so4_onelevel", "so4_edges",
         "anthro_fire0", "anthro_fire1", "anthro_fire2", "anthro_fire2dec", "anthro_edges", "seas_random", "seas_edges",
         "diffusion_111", "diffusion_100", "diffusion_010", "diffusion_001", "diffusion_000")
OUTPUTS = {"dust": ("f_eta", "h_snow_fac", "ustar", "dust_flux"), "so4": ("aod_so4",)}     # the drivers: aerosol
UG = 1e9                                               # kg -> ug


def switches_of(case):
    return ACT_IN[case.split("_")[0]] + (("fire",) if case in ("anthro_fire2", "anthro_fire2dec", "anthro_edges") else ())


@contextlib.contextmanager
def smooth_only(on):
    """The switches ``on`` at their default width, all others hard."""
    original = ia._switch_widths
    ia._switch_widths = lambda cfg: {s: WIDTH if s in on else 0.0 for s in ia._SWITCHES}
    try:
        yield
    finally:
        ia._switch_widths = original


# ---------------------------------------------------------------- banked cases
def bank_values(case, out):
    """{output, or species: value per column} of the port's arrays"""
    if "aerosol" in out:
        return {s: np.asarray(out["aerosol"])[:, i] for i, s in enumerate(SPECIES)}
    return {k: np.asarray(out[k]) * (UG if k == "dust_flux" else 1.0) for k in OUTPUTS[case.split("_")[0]]}


def without_nan_inputs(fx, ref):
    keep = ~np.char.startswith(fx["label"], "nan:") if "label" in fx else slice(None)
    n = len(fx["label"]) if "label" in fx else 0
    cut = lambda d: {k: v[keep] if n and np.ndim(v) and len(v) == n else v for k, v in d.items()}  # noqa: E731
    return cut(fx), cut(ref)


def bank_gaps(bank):
    table, distance = {}, 0.0
    for case in CASES:
        fx, ref = without_nan_inputs(*bank[case])
        with smooth_only(()):
            out = cp.port_outputs(case, fx, wrap=jax.jit)
            hard = bank_values(case, out)
            for k, v in out.items():
                if k not in ("idx", "time_weight"):
                    b = ref[k]
                    if (np.isnan(v) != np.isnan(b)).any():
                        raise SystemExit(f"{case}/{k}: NaN where ICON has none, or the reverse")
                    distance = max(distance, np.nanmax(np.abs(np.asarray(v) - b)) / np.nanmax(np.abs(b)))
        for arm in (*switches_of(case), "all"):
            if arm == "all":
                out, eager = (cp.port_outputs(case, fx, wrap=wrap, widths={}) for wrap in (jax.jit, lambda f: f))
                if any(cp.one_nan(np.asarray(eager[k])).tobytes() != cp.one_nan(np.asarray(v)).tobytes() for k, v in out.items()):
                    raise SystemExit(f"{case}: the un-jitted port differs from the jitted one")
            else:
                with smooth_only((arm,)):
                    out = cp.port_outputs(case, fx, wrap=jax.jit)
            got = bank_values(case, out)
            row = table.setdefault(arm, {}).setdefault(case, {})
            for k, v in got.items():
                if (np.isnan(v) != np.isnan(hard[k])).any():
                    raise SystemExit(f"{case}, {arm}, {k}: NaN in one form only")
                gap = np.nan_to_num(np.abs(v - hard[k]))
                if gap.any():
                    row[k] = {str(c): float(gap[c]) for c in np.flatnonzero(gap)}
                    c = int(gap.argmax())
                    at = f" ({fx['label'][c]})" if "label" in fx else ""
                    print(f"gap {arm} {case} {k}: {np.count_nonzero(gap)} columns, largest {gap[c]:.3e} at a value of "
                          f"{hard[k][c]:.3e}, column {c}{at}")
    if distance > HARD_VS_ICON:
        raise SystemExit(f"the all-hard port is {distance:.1e} from compiled ICON")
    print(f"RESULT all-hard port with XLA's functions: within {distance:.1e} of compiled ICON (of the largest value)")
    print(f"RESULT un-jitted equals jitted, all switches smooth: BITWISE ({len(CASES)} cases)")
    return table


# ---------------------------------------------------------------- planted columns
POSITIONS = (0.1, 0.3, 0.5, 0.7, 0.9)


def ratio(s):
    """a/b with ``a - b = s WIDTH (a + b)``: the band of MAX(0, a - b) is 0 < s < 1, that of MAX(a, b) -1/2 < s < 1/2."""
    return (1.0 + s * WIDTH) / (1.0 - s * WIDTH)


CFG = ia.IconAerosol2DConfig(i2daero_dust=1, i2daero_seas=1, i2daero_anthro=1)
SOURCE = ia.init_aerosol_dust_aod_source("GLOBCOVER2009")
one = lambda x: jnp.reshape(jnp.asarray(x, float), (1,))  # noqa: E731
WGRAVT = 14.0 * 0.125**2 + 17.0 * 0.125                # Fecan's threshold of loam [%]
USTART = float(ia.calc_aerosol_dust_ustart_shaolu2000(1.0, ia.calc_aerosol_dust_corrz0_raupach1993(0.05), 1.2))
CLIMATOLOGY = 0.1


def only_species(i, aod):
    """``aerosol`` with ``aod`` in the column of species ``i``, 0 in the others.  (Not ``.at[0, i].set``: XLA crashed when it
    compiled that scatter under the fixed flags.)"""
    return aod[:, None] * np.eye(len(SPECIES))[i]


def dust_source(w_so=0.0, h_snow=0.0, tcm=2.0e-3, u=12.0):
    """Dust source [1/s] of dry bare loam; the snow, wind and soil water of the arguments."""
    return ia.aerosol_dust_aod_source(CFG, SOURCE, *map(one, (0.01, w_so, h_snow, 0.0)), jnp.asarray([5]), one(0.05),
                                      jnp.asarray([20]), *map(one, (1.2, tcm, u, 0.0)))[0][0]


def nucleated(aod=0.05, temp=220.0, second_level=5.0, cosmu0=1.0):
    """Sulphate optical depth of a saturated two-level column; ``second_level`` = its temperature minus ``temp``."""
    temp = jnp.stack([one(temp), one(temp + second_level)], axis=1)
    return ia.calc_so4_nucleation(CFG, 1, 2, temp, jnp.ones((1, 2)), one(cosmu0), one(aod))[0]


def anthro_step(species, aod=0.0, clim=0.0, fire=0, **emissions):
    """Optical depth of one species after a night-time step of the anthropogenic driver over sea, without rain."""
    names = ("emi_bc", "emi_oc", "emi_so2", "emi_nh3", "emi_nox")
    column = [jnp.full((1, 2), v) for v in (1.0, 280.0, 1.0e-3)]
    fires = {k: emissions.get(k, jnp.zeros((1, 4))) for k in ("bcfire", "ocfire", "so2fire")} if fire else {}
    out = ia.prog_aerosol_2d_anthro(
        CFG._replace(i2daero_fire=fire), only_species(species, one(aod)), 360.0, 0.05, *column,
        *map(one, (0.0,) * 5), *(one(clim),) * 3, *(one(emissions.get(k, 0.0)) for k in names), jnp.asarray([False]),
        1, 2, **fires, season=ia.SeasonWeights(1, 2, 3, -0.5))
    return out[0, species]


def dust_step(aod):
    """The dust driver on a column without land, without rain."""
    tile = jnp.zeros((1, 1))
    return ia.prog_aerosol_2d_dust(
        CFG, SOURCE, only_species(4, one(aod)), 360.0, 0.05, 0.01, *map(one, (0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0)),
        one(CLIMATOLOGY), *(tile,) * 6, jnp.asarray([5]), jnp.asarray([[20]]), jnp.asarray([[False]]))[0, 4]


def seas_step(aod):
    """The sea-salt driver on a land column without rain."""
    return ia.prog_aerosol_2d_seas(CFG, only_species(0, one(aod)), 360.0, 0.05, *map(one, (0.0, 290.0)),
                                   *map(one, (0.0,) * 4), one(CLIMATOLOGY), one(0.0), jnp.asarray([True]),
                                   jnp.asarray([False]))[0, 0]


def fire_season(s):
    """Emissions of four seasons whose parabola, half a season before the middle of the second, is ``s WIDTH`` of their
    sum: (3 pre - post) / 8 = s WIDTH (pre + post)."""
    post = 1.0e-11
    return jnp.stack([post * (0.125 + s * WIDTH) / (0.375 - s * WIDTH), 0.0, post, 0.0])[None]


def diffused(species, s):
    """One of four cells that all neighbour each other, losing ``1 / ratio(s)`` of its optical depth."""
    others = np.array([[0, 1, 2, 3], [1, 0, 2, 3], [2, 0, 1, 3], [3, 0, 1, 2]])
    area, strength = 1.0e8, 20.0                       # strength = area * sum of the neighbours' coefficients
    w = strength / area / 3.0
    grid = types.SimpleNamespace(c2e2co=jnp.asarray(others), cell_area=jnp.full(4, area),
                                 geofac_n2s=jnp.tile(jnp.asarray([-3.0 * w, w, w, w]), (4, 1)))
    k = strength * getattr(CFG, "diff_coeff_" + ("ss", "org", "bc", "so4", "dust")[species])
    a = 0.1
    aod = jnp.concatenate([one(a), jnp.broadcast_to(a * (1.0 - 1.0 / (k * ratio(s))), (3,))])
    return ia.aerosol_2d_diffusion(CFG, only_species(species, aod), grid)[0, species]


def relaxed(days):
    """Optical depth that a step of 360 s towards 0 brings to the floor."""
    return ia.IconAerosol2DConfig().minfrac * CLIMATOLOGY / (1.0 - 360.0 / (days * 86400.0))


# "switch" or "switch:variant" -> result as a function of the position in the band, 0 to 1
POINTS = {
    "soil_moisture": lambda t: dust_source(w_so=WGRAVT * ratio(t) * 0.01 / 150.0),
    "dust_threshold": lambda t: dust_source(u=USTART / np.sqrt(2.0e-3) * jnp.sqrt(ratio(t))),
    "snow": lambda t: dust_source(h_snow=0.05 / ratio(t)),
    "transfer_coefficient": lambda t: dust_source(tcm=5.0e-4 * ratio(t - 0.5), u=20.0),
    "critical_level": lambda t: nucleated(temp=250.0, second_level=10.0 * jnp.log(ratio(t - 0.5)), cosmu0=0.9),
    "present_sulphate:clean": lambda t: nucleated(aod=0.5 * (1.0 - jnp.sqrt(ratio(t - 0.5)))),
    "present_sulphate:thick": lambda t: nucleated(aod=0.5 * (1.0 + jnp.sqrt(ratio(t - 0.5)))),
    "supersaturation": lambda t: nucleated(temp=243.0 + 10.0 * jnp.log(2.0 / ratio(t - 0.5) - 1.0), cosmu0=0.9),
    "nucleation": lambda t: nucleated(aod=0.2, cosmu0=(0.2 * ratio(t - 0.5) / (1.5 * 0.6**2)) ** 0.25),
    "emission_cap:organics": lambda t: anthro_step(1, emi_oc=5.0e-11 * ratio(t - 0.5)),
    **{f"emission_cap:{gas}": lambda t, gas=gas: anthro_step(3, **{f"emi_{gas}": 1.0e-10 * ratio(t - 0.5)})
       for gas in ("so2", "nh3", "nox")},
    **{f"fire:{SPECIES[i]}": lambda t, i=i, k=k: anthro_step(i, fire=2, **{k: fire_season(t)})
       for i, k in ((1, "ocfire"), (2, "bcfire"), (3, "so2fire"))},
    "floor:sea_salt": lambda t: seas_step(relaxed(1.0) * ratio(t - 0.5)),
    **{f"floor:{SPECIES[i]}": lambda t, i=i: anthro_step(i, relaxed(5.0) * ratio(t - 0.5), CLIMATOLOGY) for i in (1, 2, 3)},
    "floor:dust": lambda t: dust_step(relaxed(12.0) * ratio(t - 0.5)),
    **{f"diffusion:{s}": lambda t, i=i: diffused(i, t) for i, s in enumerate(SPECIES)},
}


def planted_gaps():
    table = {}
    for name, f in POINTS.items():
        own, values = name.split(":")[0], {}
        for arm, on in (("hard", ()), ("own", (own,)), ("others", [s for s in ia._SWITCHES if s != own]), ("all", None)):
            with contextlib.nullcontext() if on is None else smooth_only(on):       # None: CFG, the default widths
                values[arm] = np.array([float(f(jnp.asarray(t))) for t in POSITIONS])
        if (values["own"] != values["all"]).any() or (values["others"] != values["hard"]).any():
            raise SystemExit(f"planted {name}: another switch acts too: {values}")
        gap = values["all"] / values["hard"] - 1.0
        if not (np.abs(gap) > 0.0).all():
            raise SystemExit(f"planted {name}: no gap at some position: {gap}")
        table[name] = gap.tolist()
        print(f"RESULT planted {name}: relative gap " + ", ".join(f"{g:+.2e}" for g in gap))
    return table


def main():
    bank, target = map(Path, sys.argv[1:])
    if not jax.config.jax_enable_x64:
        raise SystemExit("run with JAX_ENABLE_X64=1")
    table = dict(bank=bank_gaps(cp.files(bank)), planted=planted_gaps(), jit_equals_eager=CASES)
    target.write_text(json.dumps(table, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
