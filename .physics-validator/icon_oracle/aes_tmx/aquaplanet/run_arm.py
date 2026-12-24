"""One run of the ICON TMX aquaplanet comparison: scripts/run/run_amip.py plus a start perturbation and budgets.

    python run_arm.py ARM MEMBER OUTPUT_DIR DAYS [more run_amip options]        # from the repo root, x64

ARM is none, tmx or tmx_exact, MEMBER 1 (no perturbation) or 2. The arms differ in ``ARMS`` only; every other
choice of the plan is in ``COMMON``. Nothing in the model is edited. Two things are done from outside:

* member 2's start gets one fixed random temperature field (``start_state.npz`` holds the start and the field);
* every step's global budgets, and every day's mean fields, go to ``daily_NNNN.npz`` (``Recorder``); the
  temperature right before and after TMX is read out of the compiled step by a host callback.

The step is 540 s, not the plan's 600 s: at level 4 the driver's own rule (``core.cfl``) allows at most 550 s and
would silently run 450 s instead; 540 s is the largest step below it that divides a day (vote P1).

RUN_ARM_BARE=1 switches the recorder off (measured: the run stays the same bit by bit). Units and signs are in
``FLUXES`` and ``Recorder``; ``analyse.py`` reads the files. The votes P1-P14 are in this file's commit messages.
"""
import functools
import json
import os
import pathlib
import resource
import sys
import time

import numpy as np

ARMS = {"none": ["--turbulence", "none", "--no-icon-tmx-exact"],
        "tmx": ["--turbulence", "icon_tmx", "--no-icon-tmx-exact"],
        "tmx_exact": ["--turbulence", "icon_tmx", "--icon-tmx-exact"]}
DT = 540
COMMON = f"""--config config/icon_port/icon_nh_tmx.yaml --allow-disabled-physics
 --discretization icon --grid-type mpas --column-lane --resolution 4 --nlev 40 --dt {DT} --start-day 0 --precision fp64
 --dataset analytical --ic default --t-init 300 --rh-init 0.7 --topography flat --land-model none
 --radiation gray --rad-update-steps 1 --physics-update-steps 1 --no-diurnal-cycle
 --microphysics kessler --kessler-variant escomp --convection none --gravity-wave-drag none
 --surface-bulk-scheme constant --no-energy-fixer --no-fix-mass
 --diag-days 1 --checkpoint-days 1 --seed 0""".split()
PERTURBATION_K, PERTURBATION_SEED = 0.1, 20261224      # standard deviation, normal, every cell and level

#: surface and top fluxes the driver publishes; up = into the air at the surface, W m-2, kg m-2 s-1, Pa
FLUXES = ("shflx_sfc", "lhflx_sfc", "evap_sfc", "precip",       # + up, + up, + up, + down
          "taux_sfc", "tauy_sfc",                               # + = the surface gains momentum; absent without TMX
          "sw_net_sfc", "lw_net_sfc",                           # + into the surface
          "sw_down_toa", "sw_up_toa", "lw_up_toa", "rad_absorbed_above_top")     # sunlight kept above the model top


def temperature(nat, names):
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import tv_factor
    return nat.theta_v * nat.exner / tv_factor(nat.tracers, names)


def budgets(nat, names, g, m):
    """Global integrals per square metre of Earth, and extremes, of a native state (energy: the lane's
    ``c_vd T + L_v q_v + g z + K``, ``icon_nh_column.apply_with_sedimentation``)."""
    import jax.numpy as jnp
    from legoesm import constants as c
    from legoesm.atmosphere.dynamics.gcm.icon_nh import cell_kinetic_energy_h, cell_kinetic_energy_w
    from legoesm.core.conservation import WATER_MASS_SPECIES
    T, mass = temperature(nat, names), nat.rho * m.ddqz_z_full
    q = {k: nat.tracers[:, :, i] for i, k in enumerate(names)}
    water = sum(q[k] for k in names if k in WATER_MASS_SPECIES)

    def total(f):
        return (g.cell_area[:, None] * mass * f).sum() / g.cell_area.sum()
    ke = cell_kinetic_energy_h(nat.vn, g) + cell_kinetic_energy_w(nat.w)
    out = dict(m_dry=total(1.0 - water), m_water=total(water), e_internal=c.c_vd * total(T),
               e_latent=c.L_v * total(q["q_v"]),  # latent-ok: reference energy definition
               e_height=c.g * total(m.z_mc), e_kinetic=total(ke),
               T_min=T.min(), T_max=T.max(), vn_max=jnp.abs(nat.vn).max(), w_max=jnp.abs(nat.w).max())
    out.update({f"m_{k}": total(q[k]) for k in names}, **{f"min_{k}": q[k].min() for k in names})
    return out, T, ke


def neighbour_range(x, c2e2c, x_sfc):
    """Range of ``x`` over each cell, its 3 side neighbours, the layers above and below and, for the
    lowest layer, the surface value."""
    pad = np.concatenate([x[:, :1], x, x_sfc[:, None]], axis=1)
    stack = [x, pad[:, :-2], pad[:, 2:]] + [x[c2e2c[:, j]] for j in range(3)]
    return np.minimum.reduce(stack), np.maximum.reduce(stack)


def column_range(x, c2e2c, x_sfc):
    """The same over the whole own column, the 3 neighbour columns and the surface value."""
    def spread(f):
        col = f.reduce(x, axis=1)
        return f.reduce([col, x_sfc] + [col[c2e2c[:, j]] for j in range(3)])[:, None]
    return spread(np.minimum), spread(np.maximum)


def tmx_excess(T0, T1, ke_heat, T_sfc, z, c2e2c, dry_lapse, tol=(1.0e-6, 1.0e-2)):
    """How far TMX's temperature leaves the range before it [K]: ``A`` temperature against the neighbours,
    ``B`` temperature brought dry-adiabatically to the ground, without the heat of the lost kinetic energy,
    ``C`` as B against whole columns. Per kind: largest excess, its cell and level, number of cells above each tol."""
    up0, up1 = T0 + dry_lapse * z, T1 - ke_heat + dry_lapse * z
    out = {}
    for kind, new, (lo, hi) in (("A", T1, neighbour_range(T0, c2e2c, T_sfc)),
                                ("B", up1, neighbour_range(up0, c2e2c, T_sfc)),
                                ("C", up1, column_range(up0, c2e2c, T_sfc))):
        x = np.maximum(new - hi, lo - new)
        i, k = np.unravel_index(np.argmax(x), x.shape)
        out.update({f"tmx_{kind}_max": max(x[i, k], 0.0), f"tmx_{kind}_cell": i, f"tmx_{kind}_level": k,
                    f"tmx_{kind}_count": np.array([(x > t).sum() for t in tol])})
    return out


class Recorder:
    """Global budgets of every step and mean fields of every day.

    ``daily_NNNN.npz`` (NNNN = day at its end): one value per step of ``budgets`` after the step, of the
    area-mean fluxes, of ``h_evap`` / ``h_rain`` (heat, height and motion energy of the water crossing the
    surface, W m-2) and of the TMX range; ``start_*`` = ``budgets`` before the first step; ``mean_*`` = fields
    averaged over the steps after each step (cells x levels, or cells); ``wall`` = seconds per step.
    The heat of the water and the sunlight above the top use the state after the step, the model uses states inside
    it: for 1 K between them and 5 mm of rain a day that is 0.04 W/m2."""

    def __init__(self, drv, out, day):
        import jax
        import jax.numpy as jnp
        from legoesm import constants as c
        from legoesm.atmosphere.dynamics.gcm.icon_nh import cell_kinetic_energy_h, cell_kinetic_energy_w
        from legoesm.atmosphere.dynamics.gcm import icon_nh_column as lane
        from legoesm.atmosphere.physics.turbulence import icon_tmx as closure
        from legoesm.core.state import MPAS_SFC_DIAG_BASE_KEYS, MPAS_SFC_DIAG_EXTRA_KEYS
        self.out, self.day, self.col, self.jax = pathlib.Path(out), day, drv.model, jax
        self.dt = float(drv.config.dycore.dt)
        self.per_day = round(86400.0 / self.dt)
        self.keys = MPAS_SFC_DIAG_BASE_KEYS + MPAS_SFC_DIAG_EXTRA_KEYS
        col, g, m, names = self.col, self.col.grid, self.col.dyn.metrics, self.col.tracer_names
        self.z, self.c2e2c, self.lapse = np.asarray(m.z_mc), np.asarray(g.c2e2c), c.g_icon / c.c_pd
        self.tmx, self.gray = [], None

        @jax.jit
        def diagnose(nat, sfc, T_sfc, gray):
            if "rad_absorbed_above_top" not in sfc:       # gray radiation takes this sunlight out and does not report it
                p = lane._pressures(nat, m)[1]
                sfc = dict(sfc, rad_absorbed_above_top=sfc["sw_down_toa"] * -jnp.expm1(
                    -gray["sw_tau_0"] * (p[:, 0] / p[:, -1]) ** gray["sw_exponent"]))
            s, T, ke = budgets(nat, names, g, m)
            u, v = lane.cell_wind(nat.vn, g)
            area = g.cell_area / g.cell_area.sum()
            f = dict(sfc, T_sfc=T_sfc, T=T, u=u, v=v, w=nat.w, rho=nat.rho,
                     **{k: nat.tracers[:, :, i] for i, k in enumerate(names)})
            s.update({k: (area * x).sum() for k, x in sfc.items()})
            s["h_evap"] = (area * sfc["evap_sfc"] * (c.c_vd * T[:, -1] + c.g * m.z_mc[:, -1])).sum()
            s["h_rain"] = (area * sfc["precip"] * (c.c_vd * T[:, -1] + c.g * m.z_ifc[:, -1] + ke[:, -1])).sum()
            return s, f
        self.diagnose = diagnose
        self.start = {f"start_{k}": np.asarray(v) for k, v in jax.jit(
            lambda n: budgets(n, names, g, m)[0])(drv.state.native).items()}
        self.reset()

        if col.tmx is not None:
            inner, cfg, seen = col._apply_tmx, col.tmx, {}
            icon_heat = closure.update_energy_tendencies       # ICON's form: called once per step, result unchanged

            def with_heat(dt, factor, mair, cvair, *a):
                out = icon_heat(dt, factor, mair, cvair, *a)
                seen["heat"] = out[0] / cvair * dt
                return out
            closure.update_energy_tendencies = with_heat

            def apply_tmx(nat, tend, dt):
                new = inner(nat, tend, dt)
                if cfg.icon_exact:
                    heat = seen.pop("heat")
                else:                                          # as icon_nh_tmx.tmx_step books it
                    kin = [cell_kinetic_energy_h(n.vn, g) + cell_kinetic_energy_w(n.w) for n in (nat, new)]
                    q = {k: new.tracers[:, :, i] for i, k in enumerate(names)}
                    cv = closure.cv_moist_icon(*(q.get(k, 0.0) for k in ("q_v", "q_c", "q_i", "q_r", "q_s", "q_g")))
                    heat = cfg.dissipation_factor * (nat.rho / new.rho * kin[0] - kin[1]) / cv
                jax.debug.callback(lambda *a: self.tmx.append([np.asarray(x) for x in a]),
                                   temperature(nat, names), temperature(new, names), heat, ordered=True)
                return new
            col._apply_tmx = apply_tmx
        self.inner_step, col.step = col.step, self.step

    def reset(self):
        self.rows, self.sums, self.wall = [], None, time.time()

    def step(self, state, dt, physics_fn=None, forcing=None, phys_state=None):
        new = self.inner_step(state, dt, physics_fn=physics_fn, forcing=forcing, phys_state=phys_state)
        sfc = {k: getattr(v, "data", v) for k, v in zip(self.keys, self.col._sfc_diag) if k in FLUXES and v is not None}
        T_sfc = forcing["T_sfc"].reshape(-1)
        if self.gray is None:                              # the settings the driver recorded for this very run
            manifest = json.loads((self.out / "run_manifest.json").read_text())
            gray = manifest["config"]["resolved_physics"]["radiation"]["gray"]
            self.gray = {k: gray[k] for k in ("sw_tau_0", "sw_exponent")}
        row, fields = self.diagnose(new.native, sfc, T_sfc, self.gray)
        self.sums = fields if self.sums is None else self.jax.tree.map(lambda a, b: a + b, self.sums, fields)
        row = {k: np.asarray(v) for k, v in row.items()}
        if self.col.tmx is not None:
            self.jax.effects_barrier()
            (before_after,), self.tmx[:] = tuple(self.tmx), []
            row.update(tmx_excess(*before_after, np.asarray(T_sfc), self.z, self.c2e2c, self.lapse))
        now = time.time()
        row["wall"], self.wall = now - self.wall, now
        self.rows.append(row)
        if len(self.rows) == self.per_day:
            self.flush()
        return new

    def flush(self):
        n = len(self.rows)
        self.day += 1
        path = self.out / f"daily_{self.day:04d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, dt=self.dt, day=self.day, **self.start,
                 **{k: np.array([r[k] for r in self.rows]) for k in self.rows[0]},
                 **{f"mean_{k}": np.asarray(v / n, dtype=np.float32) for k, v in self.sums.items()})
        os.replace(tmp, path)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
        print(f"[run_arm] day {self.day}: {sum(r['wall'] for r in self.rows):.1f} s, first step {self.rows[0]['wall']:.1f} s, "
              f"median step {np.median([r['wall'] for r in self.rows]):.3f} s, peak memory {rss:.2f} GB", flush=True)
        self.start = {k: self.rows[-1][k[len("start_"):]] for k in self.start}
        self.reset()


def prepare(drv, member, out, start_day):
    """Perturb and store a fresh start, check the step the driver really uses, attach the recorder."""
    col = drv.model
    if drv.config.dycore.dt != DT:
        raise RuntimeError(f"the driver runs with dt={drv.config.dycore.dt}, not {DT}")
    if not start_day:
        field = np.zeros(drv.state.T.data.shape)
        if member == 2:
            field = np.random.default_rng(PERTURBATION_SEED).normal(0.0, PERTURBATION_K, field.shape)
            # a temperature edit of the column state is heat at fixed density: no mass changes
            warm = drv.state._replace(T=drv.state.T.replace(data=drv.state.T.data + field))
            drv.state = col.from_bundle(col.to_bundle(warm))
        nat = drv.state.native
        np.savez(out / "start_state.npz", field=field, tracer_names=np.array(col.tracer_names),
                 grid_digest=np.array(col.grid_digest()),
                 **{k: np.asarray(v) for k, v in nat._asdict().items() if v is not None})
    # what the run manifest does not hold: the time step in use and the objects built outside the pipeline
    m = col.dyn.metrics
    (out / "runtime.json").write_text(json.dumps(dict(
        dt_in_use=drv.config.dycore.dt, dycore=col.dyn.config._asdict(), tracers=list(col.tracer_names),
        tracer_transport=col.dyn.tracer_config._asdict(), tmx=None if col.tmx is None else col.tmx._asdict(),
        half_level_heights=[float(z) for z in np.asarray(m.vct_a)]), indent=1, default=str))
    if os.environ.get("RUN_ARM_BARE") != "1":
        Recorder(drv, out, round(start_day or 0))


def main():
    arm, member, out, days = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
    if member not in (1, 2):
        raise SystemExit(f"member must be 1 or 2, got {member}")
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, "scripts/run")
    import run_amip
    from legoesm.driver.model_driver import ModelDriver
    run = ModelDriver.run

    @functools.wraps(run)
    def prepared_run(self, *a, **k):
        prepare(self, member, out, k.get("start_day"))
        return run(self, *a, **k)
    ModelDriver.run = prepared_run
    argv = COMMON + ARMS[arm] + ["--days", str(days), "--output", str(out)] + sys.argv[5:]
    print("[run_arm] run_amip.py " + " ".join(argv), flush=True)
    return run_amip.main(argv)


if __name__ == "__main__":
    sys.exit(main())
