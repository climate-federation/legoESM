"""Checkpoint save/restore for the RCEMIP plane-CRM run.

Saves the full prognostic state (u, v, w, theta', rho', tracers, phis) + the global
step and sim-time to a compressed npz, so a long run can RESUME after a crash, a
fix, or a manual stop instead of re-spinning from t=0. Kept separate from the
driver; the driver adds ``--checkpoint-every-days`` + ``--restart <path>`` and two
small hooks.
"""
from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from legoesm.core.tracers import N_INACT_PACKED_SLOT, N_INACT_TRACER, PARTICLE_LIQUID_PARENTS

_FIELDS = ("u", "v", "w", "theta_prime", "rho_prime", "phis", "tracers")
_NUCLEI_SLOT_STAMP = f"tracer_slot_{N_INACT_PACKED_SLOT}"


def save(ckpt_dir, step: int, t_s: float, state, keep_last: int = 3, *,
         has_n_inact: bool = False, microphysics: str | None = None,
         option_slots=None) -> Path:
    """Write ``ckpt_<step>.npz`` (and prune to the most recent ``keep_last``)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arrays = {f: np.asarray(getattr(state, f).data) for f in _FIELDS}
    if has_n_inact:
        arrays[_NUCLEI_SLOT_STAMP] = N_INACT_TRACER
    for name, slot in (option_slots or {}).items():
        arrays[f"tracer_slot_{slot}"] = name
    path = ckpt_dir / f"ckpt_{step:09d}.npz"
    if microphysics is not None:
        arrays["microphysics"] = np.asarray(microphysics)
    np.savez(path, step=step, t_s=t_s, **arrays)
    # prune
    existing = sorted(ckpt_dir.glob("ckpt_*.npz"))
    for old in existing[:-keep_last]:
        old.unlink()
    return path


# Standard liquid/ice mass slots. P3's saved declaration excludes rime 4/5.
_LIQUID_SLOTS = (1, 2)
_ICE_SLOTS = (3, 4, 5)
# (species, mass slot, number slot) of the 11-slot two-moment snow/graupel layout.
_MASS_NUMBER_SLOTS = (("snow", 4, 9), ("graupel", 5, 10))


def _evaporate_dropped_condensate(tr, theta_p, rho_p, hc, n_keep, *, ice_slots=_ICE_SLOTS):
    """Return ``(tr, theta_p, log_line_or_None)`` with every condensate MASS slot at index
    ``>= n_keep`` added to vapour (slot 0) and its latent heat removed from
    ``theta'``.

    Budget (#2812/#2813): water ``q_v + sum(q_cond)`` is unchanged cell by
    cell (signed values, so exact). Each cell is a fixed volume (density
    untouched, so the mass weights are too), so the heat is removed
    isochorically: ``T_new = T - (L_v q_liq + L_s q_ice) / c_vd`` with ``T``
    from the live dry EOS (``p = rho R_d T``), and ``theta`` rebuilt from
    ``T_new`` at that density. ``c_vd*T + L_v*q_v - L_f*q_ice`` is then
    conserved per cell to round-off. This is the finite-step form of the
    plane microphysics bridge's increment ``dtheta = L dq / (c_pd Exner)``,
    which at fixed density is ``dT = L dq / c_vd``.
    """
    from legoesm import constants
    from legoesm.atmosphere.physics.thermodynamics import (
        potential_temperature_from_temperature,
        pressure_from_eos,
        sanitize_theta_rho,
    )
    n = tr.shape[-1]
    liq = [k for k in _LIQUID_SLOTS if n_keep <= k < n]
    ice = [k for k in ice_slots if n_keep <= k < n]
    if not (liq or ice):
        return tr, theta_p, None
    if hc is None:
        raise ValueError(
            "rce_checkpoint.load: dropping condensate slots "
            f"{liq + ice} needs hc (theta_ref/rho_ref) to return the water "
            "to vapour with its latent heat; pass hc=")
    zero = jnp.zeros_like(tr[..., 0])
    q_liq = sum((tr[..., k] for k in liq), zero)
    q_ice = sum((tr[..., k] for k in ice), zero)
    theta_tot, rho_tot = sanitize_theta_rho(hc.theta_ref + theta_p,
                                            hc.rho_ref + rho_p)
    p = pressure_from_eos(rho_tot, theta_tot)
    T = theta_tot * (p / constants.p_ref) ** constants.kappa
    T_new = T - (constants.L_v * q_liq + constants.L_s * q_ice) / constants.c_vd  # latent-ok: reference energy definition
    t_floor = float(potential_temperature_from_temperature(0.0, constants.p_ref))
    if float(jnp.min(T_new)) <= t_floor:
        # The EOS helpers clip T at this floor, which would break the budget.
        raise ValueError(
            "rce_checkpoint.load: returning condensate to vapour cools a cell "
            f"to {float(jnp.min(T_new)):.1f} K, at or below the EOS floor "
            f"{t_floor:.0f} K; the checkpoint's condensate is unphysical.")
    theta_new = potential_temperature_from_temperature(
        T_new, rho_tot * constants.R_d * T_new)
    dtheta = theta_tot - theta_new
    theta_p = theta_p - dtheta
    tr = tr.at[..., 0].add(q_liq + q_ice)
    for k in liq + ice:
        tr = tr.at[..., k].set(0.0)
    n_col = q_liq.size // q_liq.shape[-1]
    col = float(jnp.sum(rho_tot * hc.dz * (q_liq + q_ice))) / n_col
    msg = (f"  rce_checkpoint.load: returned condensate slots {liq + ice} to "
           f"vapour: {col:.4e} kg/m2 domain-mean column water, theta' "
           f"cooled by up to {float(jnp.max(dtheta)):.3f} K.")
    return tr, theta_p, msg


def load(path, state, reset_condensate: bool = False,
         seed_numbers: bool = False, hc=None, *, has_snow_number: bool,
         auto_reset_condensate: bool = False, microphysics: str | None = None,
         has_n_inact: bool = False, option_slots=None):
    """Restore arrays from ``path`` onto ``state`` (a freshly-built template of the
    SAME shapes/dtype). Returns ``(state, step, t_s)``.

    ``auto_reset_condensate`` preserves a verified continuation: the saved
    nonempty scheme identity must equal ``microphysics`` and the tracer-array
    shape must match the template. Otherwise it resets conservatively, including
    legacy checkpoints without identity. Explicit ``reset_condensate`` always
    resets, even with matching identity. The driver stamps the actual scheme
    into each new checkpoint; slot count alone does not establish identity.
    Restore option tracers by their slot stamps and zero-fill missing names.
    ``has_n_inact`` accepts the legacy nuclei-only template.
    ``has_snow_number`` identifies templates that carry snow number in slot 9
    and graupel number in slot 10; a checkpoint with snow or graupel mass but
    not its number is refused there unless condensate is reset.

    Condensate is never deleted: whatever this loader does not carry over
    (``reset_condensate``, or checkpoint slots beyond the template's) is
    returned to vapour with its latent heat removed from ``theta'``
    (:func:`_evaporate_dropped_condensate`; needs ``hc``).  Expanding
    single-moment condensate mass into a double-moment state with neither
    flag raises (mass with zero number, #2814).

    ``reset_condensate``: when restarting UNDER A DIFFERENT MICROPHYSICS SCHEME
    (especially a double-moment one), copying only the condensate MASS
    (q_c/q_r) from a single-moment checkpoint while leaving the number
    concentrations at zero is thermodynamically inconsistent (mass with no
    number ⇒ ill-defined mean particle size ⇒ blow-ups in sedimentation /
    deposition). Setting this True returns all condensate to water vapour
    (slot 0, latent heat removed) and lets the new scheme re-grow all hydrometeor species from the equilibrated
    thermodynamic state (condensate re-forms within minutes of model time).
    """
    d = np.load(path)
    options = dict(option_slots or {})
    if has_n_inact:
        options[N_INACT_TRACER] = N_INACT_PACKED_SLOT
    saved_options = {
        str(d[key]): int(key.removeprefix("tracer_slot_")) for key in d.files
        if key.startswith("tracer_slot_")
    }
    absent = sorted(liquid for liquid, _ in PARTICLE_LIQUID_PARENTS
                    if liquid in saved_options and liquid not in options)
    if absent:
        raise ValueError(f"Checkpoint carries option tracers {absent} absent from the configured run.")
    if auto_reset_condensate:
        saved_scheme = d["microphysics"] if "microphysics" in d else None
        same_scheme = (
            saved_scheme is not None and saved_scheme.shape == ()
            and bool(microphysics)
            and saved_scheme.item() == microphysics
            and (d["tracers"].shape == state.tracers.data.shape
                 or (options and d["tracers"].shape[:-1] == state.tracers.data.shape[:-1]
                     and d["tracers"].shape[-1] >= N_INACT_PACKED_SLOT))
        )
        reset_condensate = reset_condensate or not same_scheme
        print("  rce_checkpoint.load: " + (
            f"verified {microphysics} continuation; preserving condensate."
            if same_scheme and not reset_condensate else
            "resetting condensate to vapour with latent-heat removal."))
    saved_scheme = d["microphysics"] if "microphysics" in d else None
    stamped_scheme = (saved_scheme.item() if saved_scheme is not None
                      and saved_scheme.shape == () else None)
    from legoesm.atmosphere.physics.microphysics.config import condensate_mass_slots
    saved_mass_slots = None
    if isinstance(stamped_scheme, str):
        try:
            saved_mass_slots = condensate_mass_slots(stamped_scheme)
        except ValueError:
            pass  # Unknown identity retains the legacy interpretation except for P3 below.
    if (microphysics == "p3" and saved_mass_slots is None
            and np.any(np.asarray(d["tracers"])[..., 4:6] != 0)):
        raise ValueError(
            "rce_checkpoint.load: unstamped slots 4/5 may be P3 rime or "
            "snow/graupel; the source microphysics identity is required.")
    if (microphysics and saved_mass_slots is not None
            and (stamped_scheme == "p3") != (microphysics == "p3")
            and not reset_condensate):
        raise ValueError(
            "rce_checkpoint.load: P3 rime slots cannot be reinterpreted as "
            "snow/graupel; pass reset_condensate=True to change schemes.")
    ice_slots = (_ICE_SLOTS if saved_mass_slots is None else
                 tuple(k for k in _ICE_SLOTS if k in saved_mass_slots))
    dtype = state.u.data.dtype
    repl = {}
    theta_p = jnp.asarray(d["theta_prime"], dtype=dtype)
    for f in _FIELDS:
        if f == "tracers":
            # The checkpoint's tracer slot count may differ from the template's
            # when RESTARTING UNDER A DIFFERENT MICROPHYSICS SCHEME (e.g. a
            # 3-slot kessler checkpoint -> 9/11-slot morrison/thompson/p3 state).
            # The slot layout is FIXED and prefix-aligned:
            #   [0]=q_v, [1]=q_c, [2]=q_r, [3]=q_i, [4]=q_s, [5]=q_g,
            #   [6]=N_c, [7]=N_r, [8]=N_i, [9]=N_s or n_inact, [10]=N_g.
            # (P3 REUSES slots [4]/[5] as q_rim/B_rim and [3]=q_i, [8]=N_i —
            # the indices are fixed, the physical meaning of 4/5 is scheme-
            # specific. Restarting a P3 checkpoint under a non-P3 scheme, or
            # vice versa, mixes those slots; use ``reset_condensate=True``.)
            # So copy the checkpoint's slots into the template's leading slots
            # (preserving q_v/q_c/q_r) and leave any extra slots at their
            # template value (zero) to spin up. If the checkpoint carries MORE
            # slots than the template, trailing condensate MASS is returned to
            # vapour (with its latent heat) and trailing NUMBER slots dropped.
            ckpt_tr = jnp.asarray(d[f], dtype=dtype)
            tmpl = getattr(state, f).data
            n_tmpl = tmpl.shape[-1]
            # Keep the legacy prefix copy for non-option layouts. With option
            # tracers, slots after the first nine are only copied by name.
            saved_full = ckpt_tr
            if options or saved_options:
                if "q_h" in saved_options and ("q_h" not in options or reset_condensate):
                    ckpt_tr, theta_p, msg = _evaporate_dropped_condensate(
                        ckpt_tr, theta_p, jnp.asarray(d["rho_prime"], dtype=dtype),
                        hc, N_INACT_PACKED_SLOT, ice_slots=(saved_options["q_h"],))
                    if msg:
                        print(msg)
                ckpt_tr = ckpt_tr[..., :N_INACT_PACKED_SLOT]
            for slot in options.values():
                tmpl = tmpl.at[..., slot].set(0)
            # reset: keep only q_v (slot 0). Either way, condensate MASS in a
            # slot not carried over goes back to vapour with its latent heat.
            n_keep = 1 if reset_condensate else min(ckpt_tr.shape[-1], n_tmpl)
            ckpt_tr, theta_p, msg = _evaporate_dropped_condensate(
                ckpt_tr, theta_p, jnp.asarray(d["rho_prime"], dtype=dtype),
                hc, n_keep, ice_slots=ice_slots)
            if msg:
                print(msg)
            ckpt_tr = ckpt_tr[..., :n_keep]
            n_ckpt = ckpt_tr.shape[-1]
            if n_ckpt == n_tmpl:
                new_tr = ckpt_tr
            elif n_ckpt < n_tmpl:
                # Guard: copying single-moment condensate MASS (q_c/q_r) into a
                # double-moment template (which carries N_c/N_r/N_i at slots
                # 6-8) while those number slots stay zero is thermodynamically
                # inconsistent (mass with no number ⇒ ill-defined mean particle
                # size ⇒ blow-ups). Refuse; ask for reset_condensate or seed_numbers.
                if (not reset_condensate and not seed_numbers
                        and n_tmpl >= 7 and n_ckpt <= 6):
                    raise ValueError(
                        f"rce_checkpoint.load: expanding a {n_ckpt}-slot "
                        f"checkpoint into a {n_tmpl}-slot (double-moment) state "
                        f"with reset_condensate=False and seed_numbers=False "
                        f"would copy condensate MASS with zero number "
                        f"concentration — inconsistent and can blow up. Pass "
                        f"--restart-reset-condensate (condensate returned to "
                        f"vapour) or --restart-seed-numbers (keep loading, "
                        f"seed N), or use a fresh output directory.")
                for name, mass, number in _MASS_NUMBER_SLOTS:
                    if (has_snow_number and not options and not reset_condensate
                            and mass < n_ckpt <= number < n_tmpl
                            and jnp.any(ckpt_tr[..., mass] != 0)):
                        raise ValueError(
                            f"rce_checkpoint.load: the checkpoint would keep "
                            f"{name} mass with no {name} number. Pass "
                            "--restart-reset-condensate to return condensate to vapour.")
                new_tr = tmpl.at[..., :n_ckpt].set(ckpt_tr)
                full_option_restart = (saved_full.shape[-1] == n_tmpl and options
                                       and all(name in saved_options for name in options))
                if seed_numbers and not reset_condensate and n_tmpl >= 8 and not full_option_restart:
                    # CONDENSATE-PRESERVING restart for a double-moment scheme:
                    # keep the single-moment condensate MASS (q_c slot 1, q_r
                    # slot 2 — so updrafts stay LOADED and don't overshoot on
                    # restart) and seed CONSISTENT number concentrations so the
                    # mean particle mass is physical. N_r [#/kg] = q_r / x_r with
                    # a typical raindrop mass x_r; N_c is left to the scheme's
                    # specified-Nc fallback (effective_Nc → Nc_0 where N_c<1).
                    # Avoids BOTH the mass-without-number blow-up AND the
                    # unloaded-updraft spin-up shock that runs Thompson's
                    # convection away under RRTMGP.
                    x_r_seed = 1.0e-8  # ~0.27 mm-diameter drizzle drop [kg]
                    q_r_seed = jnp.clip(new_tr[..., 2], 0.0)
                    N_r_seed = q_r_seed / x_r_seed            # [#/kg]
                    new_tr = new_tr.at[..., 7].set(N_r_seed)
            else:
                # Only number slots can remain beyond the template here; the
                # mass ones were returned to vapour above.
                new_tr = ckpt_tr[..., :n_tmpl]
            if not reset_condensate:
                for name, slot in options.items():
                    if name in saved_options:
                        new_tr = new_tr.at[..., slot].set(saved_full[..., saved_options[name]])
            repl[f] = getattr(state, f).replace(data=new_tr)
        elif f == "theta_prime":
            pass  # set after the tracer pass (it may cool theta')
        else:
            repl[f] = getattr(state, f).replace(
                data=jnp.asarray(d[f], dtype=dtype))
    repl["theta_prime"] = state.theta_prime.replace(data=theta_p)
    return state._replace(**repl), int(d["step"]), float(d["t_s"])


def latest(ckpt_dir):
    """Path to the newest checkpoint in ``ckpt_dir`` (or None)."""
    files = sorted(Path(ckpt_dir).glob("ckpt_*.npz"))
    return files[-1] if files else None
