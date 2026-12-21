"""ICON 2026.10 explicit sedimentation in density units, top-first columns.

The driver uses one box-tracking step per species. The non-NEC donor-cell
core and repeated substeps are available to the routine fixtures. Each
internal flux enters two adjacent cells with opposite signs.

KNOWN DIFFERENCE at smooth widths. The remaining travel distance, layer
caps, flux limiter and sphere number bounds use the shared RULE 5 widths.
Zero widths recover the Fortran arithmetic. The maximum scaled output gap is
0.00540253 across natural banked columns and 0.00849336 across the targeted
columns. The column budget still uses the same flux at both sides of each
internal face. Per-column gaps are in icon_2mom_rem_a_smooth_gaps.json.
"""

import jax
import jax.numpy as jnp

from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, fmax


__physics_contract__ = {
    "summary": "Explicit two-moment sedimentation by finite-volume flux divergence.",
    "inputs": {"q": "kg/m^3", "n": "1/m^3", "vn": "m/s", "vq": "m/s",
               "adz": "1/m", "dt": "s"},
    "outputs": {"q": "kg/m^3", "n": "1/m^3", "prec": "kg/m^2/s",
                "prec3d": "kg/m^2/s", "cmax": "1"},
    "sign_convention": "Downward internal velocities are negative. Precipitation is positive downward.",
    "conserves": ["moisture"],
    "differentiable": True,
    "reference": "ICON 2026.10 mo_2mom_mcrph_processes.f90:5008,5094,5484,5697",
    "idealized_test": "tests/atmosphere/microphysics/unit/test_icon_2mom_rem_a.py",
}


def _flux_update(moments, proposal, incoming, adz, dz, dt, odt, sw):
    # MAX guarantees the outgoing moment cannot exceed the available reservoir.
    outgoing = sw.max(proposal, incoming - moments * dz * odt)
    return moments + (outgoing - incoming) * adz * dt, outgoing


def _cmax(vq, adz, dt):
    # Diagnostic only. The driver never uses cmax to choose its step count.
    return jnp.max(fmax(jnp.zeros_like(vq), -vq * adz * dt), axis=1)


def sedi_icon_box_core(q, n, vn, vq, adz, dt, sw: Switches, *, ql=None, vl=None, raw_icon=False):
    """Translate the non-NEC box core, with velocities at each lower face."""
    moments = _stack_moments(n, q, ql)
    velocity = _stack_moments(vn, vq, vl)
    adz = adz.T
    dz = 1.0 / adz
    odt = 1.0 / dt
    nlev = q.shape[1]
    levels = jnp.arange(nlev)
    # Add sources top to bottom, in ICON's accumulation order. The distance
    # to a lower face sums the intervening cells in source order as well.
    def source(sums, k):
        displacement = velocity[k] * dt

        def target(distance, inputs):
            j, depth = inputs
            distance = jnp.where(j > k, distance + depth, distance)
            remaining = -distance - displacement
            overlap = sw.pos(jnp.where(distance < -displacement, remaining, 0.0),
                             remaining, distance - displacement)
            contribution = moments[k] * sw.min(dz[k], overlap)
            return distance, jnp.where(j >= k, contribution, 0.0)

        _, contribution = jax.lax.scan(target, jnp.zeros_like(displacement), (levels, dz))
        return sums + contribution, None

    sums, _ = jax.lax.scan(source, jnp.zeros_like(moments), levels)
    proposed = -sums * odt

    def advect(incoming, inputs):
        old, proposal, inv_depth, depth = inputs
        new, outgoing = _flux_update(old, proposal, incoming, inv_depth, depth, dt, odt, sw)
        if ql is not None and not raw_icon:
            new = _remaining_moments(old, outgoing, incoming, inv_depth, depth, dt, odt)
        return outgoing, (new, _precipitation(outgoing, raw_icon))

    _, (new, prec3d) = jax.lax.scan(advect, jnp.zeros_like(moments[0]),
                                    (moments, proposed, adz, dz))
    return _core_output(new, prec3d, vq, adz.T, dt)


def sedi_icon_core(q, n, vn, vq, adz, dt, sw: Switches, *, ql=None, vl=None, raw_icon=False):
    """Translate the non-NEC core's upward donor traversal and in-place reads."""
    moments = _stack_moments(n, q, ql)
    velocity = _stack_moments(vn, vq, vl)
    adz = adz.T
    dz = 1.0 / adz
    odt = 1.0 / dt
    levels = jnp.arange(q.shape[1])

    def advect(carry, k):
        updated, incoming = carry
        courant = -velocity[k] * adz[k] * dt
        initial = updated[k] * dz[k] * sw.min(courant, 1.0)

        def donor(carry, offset):
            cfl, total = carry
            j = jnp.maximum(k - offset, 0)
            residual = sw.pos(jnp.where(cfl > 1.0, cfl - 1.0, 0.0), cfl - 1.0, cfl + 1.0)
            next_cfl = residual * adz[j] * dz[j + 1]
            mass = updated[j] * dz[j] * sw.min(next_cfl, 1.0)
            active = offset <= k
            if not sw.diff:
                # Preserve the source's signed zero when the loop does not run.
                active = active & (cfl > 1.0)
            return (next_cfl, jnp.where(active, total + mass, total)), None

        (_, summed), _ = jax.lax.scan(donor, (courant, initial), levels[1:])
        new, outgoing = _flux_update(updated[k], -summed * odt, incoming, adz[k], dz[k], dt, odt, sw)
        if ql is not None and not raw_icon:
            new = _remaining_moments(updated[k], outgoing, incoming, adz[k], dz[k], dt, odt)
        return (updated.at[k].set(new), outgoing), _precipitation(outgoing, raw_icon)

    (new, _), prec3d = jax.lax.scan(advect, (moments, jnp.zeros_like(moments[0])), levels)
    return _core_output(new, prec3d, vq, adz.T, dt)


def _stack_moments(number, mass, liquid):
    moments = (number.T, mass.T) if liquid is None else (number.T, mass.T, liquid.T)
    return jnp.stack(moments, axis=1)


def _remaining_moments(old, outgoing, incoming, adz, dz, dt, odt):
    # Measure the remainder from the same flux floor that limits outgoing.
    # A completely depleted cell then returns exactly zero in float64.
    floor = incoming - old * dz * odt
    return (outgoing - floor) * adz * dt


def _precipitation(outgoing, raw_icon):
    if raw_icon:
        return -outgoing[1] - outgoing[2]
    return -outgoing[1]


def _core_output(new, prec3d, vq, adz, dt):
    mass, number = new[:, 1].T, new[:, 0].T
    diagnostics = (prec3d[-1], prec3d.T, _cmax(vq, adz, dt))
    if new.shape[1] == 2:
        return mass, number, *diagnostics
    return mass, number, new[:, 2].T, *diagnostics


def _box_steps(q, n, adz, dt, sw, velocity, number_bounds, substeps):
    step_dt = dt / substeps
    prec3d = jnp.zeros_like(q)
    cmax = jnp.zeros_like(q[:, 0])

    def advance(_, carry):
        q, n, _, cmax, amount = carry
        vn, vq = velocity(q, n)
        q, n, prec, prec3d, cfl = sedi_icon_box_core(q, n, -vn, -vq, adz, step_dt, sw)
        if number_bounds is not None:
            x_min, x_max = number_bounds
            n = sw.max(sw.min(n, q / x_min), q / x_max)
        return q, n, prec3d, jnp.maximum(cmax, cfl), amount + prec * step_dt

    q, n, prec3d, cmax, amount = jax.lax.fori_loop(0, substeps, advance, (q, n, prec3d, cmax, cmax))
    return q, n, prec3d[:, -1], prec3d, cmax, amount


def sedi_icon_rain(q, n, adz, dt, sw: Switches, velocity, *, substeps=1):
    """Rain sedimentation, refreshing the rain speeds before every substep."""
    return _box_steps(q, n, adz, dt, sw, velocity, None, substeps)


def sedi_icon_sphere(q, n, adz, dt, sw: Switches, velocity, x_min, x_max, *, substeps=1):
    """Spherical sedimentation, applying ICON's number bounds after each substep."""
    return _box_steps(q, n, adz, dt, sw, velocity, (x_min, x_max), substeps)


def sedimentation_explicit(state, c, adz, dt, sw, species, rain_speed, sphere_speed, ldass_lhn, *,
                           lwf_transport=None):
    """ICON's driver order, with ``lfullyexplicit = .FALSE.`` and one step per species."""
    state = dict(state)
    lhn_flux = jnp.zeros_like(adz)
    prec = {}
    for sp, q, n in species:
        qp, np_ = state[q], state[n]
        liquid = q + "l"
        if lwf_transport is not None and liquid in state:
            lp = state[liquid]
            q_new, n_new, l_new, *diagnostics = lwf_transport(sp, qp, np_, lp)
            state[liquid] = jnp.where(jnp.any(qp > 0.0), l_new, lp) if not sw.diff else l_new
            result = q_new, n_new, *diagnostics
        elif sp == "rain":
            result = sedi_icon_rain(qp, np_, adz, dt, sw, rain_speed)
        else:
            result = sedi_icon_sphere(qp, np_, adz, dt, sw, lambda q, n: sphere_speed(sp, q, n),
                                      c[f"{sp}_x_min"], c[f"{sp}_x_max"])
        state[q], state[n], prec[sp], flux3d = result[:4]
        if not sw.diff:
            # In the hard limit also preserve the CPU ANY shortcut's zero bits.
            active = jnp.any(qp > 0.0)
            state[q] = jnp.where(active, state[q], qp)
            state[n] = jnp.where(active, state[n], np_)
            prec[sp] = jnp.where(active, prec[sp], 0.0)
            flux3d = jnp.where(active, flux3d, 0.0)
        if ldass_lhn:
            lhn_flux = lhn_flux + flux3d
    return state, prec, lhn_flux
