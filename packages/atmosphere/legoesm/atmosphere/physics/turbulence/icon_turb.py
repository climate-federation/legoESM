"""Column coupling for the ICON COSMO turbulence scheme.

ICON mo_nwp_phy_init.f90:1665,1807 initializes transfer before diffusion.
At runtime, mo_nh_interface_nwp.f90:910,1456 runs column diffusion before
surface transfer. Transfer coefficients are retained for the next call.

KNOWN DIFFERENCE (D1/W1–W5): the host supplies surface state, roughness,
and signed fluxes. ICON supplies the internal turbulence and surface-layer
profile. The host momentum flux replaces ICON's no-slip boundary condition.
W19 closes the upper liquid flux at the base of the excluded levels.
The host has no ICON plant and urban surface-area fields. The transfer
setup uses the bare-land and open-water area densities for those tiles.
The coupled update keeps the conservative flux-divergence increments.
ICON's host update clips wind tendencies and floors vapour and cloud liquid
in mo_nwp_turbdiff_interface.f90:971–1019. The face work budget here uses
midpoint winds and returns surface stress work to the lowest layer (X1).

With identical banked surface inputs, the default host bulk law and ICON
transfer differ by up to 181.834 W/m² sensible heat, 540.814 W/m² latent
heat, and 0.878022 / 0.263407 Pa in zonal / meridional stress. See
`probe_host_surface_fluxes.py` (runtime call 07, ten columns).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.standard_atmosphere import (
    StandardAtmosphereConfig,
    standard_atmosphere_temperature,
)
from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
from legoesm.atmosphere.physics.turbulence.icon_turb_diffusion import turbdiff
from legoesm.atmosphere.physics.turbulence.icon_turb_transfer import turbtran
from legoesm.atmosphere.physics.turbulence.icon_turb_utilities import IconTurbConfig, zexner
from legoesm.atmosphere.physics.turbulence.icon_turb_vertdiff import host_vertdiff
from legoesm.atmosphere.physics.turbulence.output import TurbulenceOutput
from legoesm.atmosphere.physics.turbulence.pbl_height import diagnose_pbl_height
from legoesm.atmosphere.physics.turbulence.surface_layer import (
    latent_enthalpy_correction,
    surface_fluxes_at_lowest_level,
    surface_moisture_flux,
)
from legoesm.core.smooth import sqrt_rel
from legoesm.grids.horizontal_kinematics import horizontal_deformation_divergence


__physics_contract__ = {
    "summary": ("ICON COSMO column turbulence with host surface coupling. "
                "Energy conservation here covers resolved moist enthalpy and kinetic energy."),
    "inputs": {"column": "SI, top-down", "dt": "s", "surface_flux": "W/m², Pa, kg/m²/s"},
    "outputs": {"carry": "packed ICON turbulence state", "sdss": "kg/kg"},
    "sign_convention": "Levels top-down. Heat and vapour fluxes upward, stress on air.",
    "conserves": ["moisture", "momentum", "energy"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c mo_nwp_phy_init.f90",
    "idealized_test": "tests/atmosphere/physics/turbulence/test_icon_turb.py",
}

# Physical parameters belong to IconTurbConfig in icon_turb_utilities.
__param_spec__ = {}

# User decision 2026-12-17: retain ICON ddt_tke between calls.
TKE_TENDENCY_ROW = 7
NROWS = TKE_TENDENCY_ROW + 1
ICON_TURB_KINEMATICS = "icon_turb_kinematics"

# ICON mo_nwp_phy_init.f90:421–455,780–795 and
# mo_nonhydrostatic_nml.f90:205.
_TROP_EDGE_DEG = 30.
_INNER_TROP_EDGE_DEG = 17.5
_TROP_RAMP_DEG = 5.
_SSO_SCALE_M = 300.
_SSO_OFFSET_M = 150.
_SSO_PATTERN_FLOOR = 0.01
_SSO_PATTERN_EXP = 1.5
_IMPLICIT_TRANSITION_M = 1500.
_MOIST_TOP_M = 22500.
# ICON mo_turbdiff_config.f90:188–189
_SAI_BARE_LAND = 2.
_SAI_WATER = 1.5


class IconTurbLaneConfig(NamedTuple):
    """ICON coefficients and the host's existing bulk surface config."""

    kernel: IconTurbConfig = IconTurbConfig()
    surface: SurfaceLayerConfig = SurfaceLayerConfig()
    l_hori: float | None = None  # Grid length injected by hosts with a static grid.


class IconTurbCarry(NamedTuple):
    """Half-level turbulence and full-level lagged SSO acceleration.

    ``tke`` is ICON's turbulent velocity variable, in m/s. Transfer
    coefficients are per column. ``ut_sso`` and ``vt_sso`` exclude the
    unused surface interface in this view.
    """

    tke: jax.Array
    tkvm: jax.Array
    tkvh: jax.Array
    rcld: jax.Array
    tcm: jax.Array
    tch: jax.Array
    tvm: jax.Array
    tvh: jax.Array
    tfm: jax.Array
    tfh: jax.Array
    tfv: jax.Array
    tkr: jax.Array
    ut_sso: jax.Array
    vt_sso: jax.Array
    tketens: jax.Array


def icon_turb_carry_shape(ncol, nlev):
    if nlev + 1 < 8:
        raise ValueError("turbulence='icon_turb' requires nlev + 1 >= 8")
    return ncol, NROWS, nlev + 1


def require_icon_turb_carry(stored, ncol, nlev):
    """C4: a missing or legacy placeholder must never cold-start a step."""
    expected = icon_turb_carry_shape(ncol, nlev)
    if stored is None or stored.shape != expected:
        raise ValueError(
            f"turbulence='icon_turb' requires PhysicsState.icon_turb_state of "
            f"shape {expected}, got {getattr(stored, 'shape', None)}. "
            "Use ICON cold-start initialization or restore a complete checkpoint."
        )
    return stored


def pack_icon_turb_carry(carry: IconTurbCarry):
    ncol, nhalf = carry.tke.shape
    icon_turb_carry_shape(ncol, nhalf - 1)
    coefficients = jnp.stack(carry[4:12], axis=1)
    coefficients = jnp.pad(coefficients, ((0, 0), (0, nhalf - 8)))
    rows = [carry.tke, carry.tkvm, carry.tkvh, carry.rcld, coefficients,
            jnp.pad(carry.ut_sso, ((0, 0), (0, 1))),
            jnp.pad(carry.vt_sso, ((0, 0), (0, 1)))]
    rows.insert(TKE_TENDENCY_ROW, carry.tketens)
    return jnp.stack(rows, axis=1)


def unpack_icon_turb_carry(packed):
    ncol, _, nhalf = packed.shape
    require_icon_turb_carry(packed, ncol, nhalf - 1)
    return IconTurbCarry(
        *(packed[:, row] for row in range(4)),
        *(packed[:, 4, slot] for slot in range(8)),
        packed[:, 5, :-1], packed[:, 6, :-1], packed[:, TKE_TENDENCY_ROW],
    )


def with_icon_sso(packed, ut_sso, vt_sso):
    """Replace just the prior-step orographic acceleration rows (Q1/W16)."""
    return packed.at[:, 5, :-1].set(ut_sso.astype(packed.dtype)).at[:, 6, :-1].set(
        vt_sso.astype(packed.dtype))


class IconTurbColumn(NamedTuple):
    """Host column fields on full levels, except interface height and pressure."""

    u: jax.Array
    v: jax.Array
    temperature: jax.Array
    q_v: jax.Array
    q_c: jax.Array
    p_full: jax.Array
    p_half: jax.Array
    z_full: jax.Array
    z_half: jax.Array
    rho: jax.Array
    layer_mass: jax.Array


class IconTurbSurface(NamedTuple):
    """Host surface fields and ICON static circulation/tropics inputs."""

    T_sfc: jax.Array
    q_sfc: jax.Array
    z0: jax.Array
    land_frac: jax.Array
    sea_ice_frac: jax.Array
    sai: jax.Array
    l_pat: jax.Array
    trop_mask: jax.Array
    innertrop_mask: jax.Array


class IconTurbInitialization(NamedTuple):
    column: IconTurbColumn
    surface: IconTurbSurface
    l_hori: jax.Array
    k1500m: int | jax.Array
    dt: float


def _working_column(column, surface, l_hori):
    """Use the promoted host dtype throughout ICON's vertical recurrences."""
    dtype = jnp.result_type(*column, *surface, l_hori)
    return jax.tree.map(lambda x: jnp.asarray(x, dtype=dtype), (column, surface, l_hori))


def icon_turb_reference_indices(coord):
    """W9/W10 one-based indices on the dry resting reference geometry."""
    # mo_nwp_phy_init.f90:780–794 and mo_nonhydrostatic_config.f90:123–129
    # both initialize to 1. Their bottom-up scans keep the topmost match.
    if hasattr(coord, "reference_z_half"):
        z_half = coord.reference_z_half
        z_full = 0.5 * (z_half[:-1] + z_half[1:])
    elif hasattr(coord, "z_half"):
        z_full, z_half = coord.z_full, coord.z_half
    else:
        p_ref = getattr(coord, "p_ref", constants.p_ref)
        p_full = coord.pressure_at_full(jnp.asarray(p_ref))
        p_half = coord.pressure_at_half(jnp.asarray(p_ref))
        dry_reference = StandardAtmosphereConfig(T_sfc_equator_K=constants.icon_ref_t0sl_bg)
        temperature = standard_atmosphere_temperature(
            jnp.asarray(0.), p_full / p_ref, dry_reference)
        z_full, z_half = compute_heights_from_sigma(temperature[None], p_half[None])
        z_full, z_half = z_full[0], z_half[0]
    crossing = (z_half[:-1] >= _IMPLICIT_TRANSITION_M) & (z_half[1:] < _IMPLICIT_TRANSITION_M)
    return jnp.argmax(crossing) + 1, jnp.argmax(z_full < _MOIST_TOP_M) + 1


def with_icon_turb_kinematics(forcing, phys_state, u, v, grid, *, geographic_winds=False):
    """H5: prepare the full-level pair on the real grid for a column adapter."""
    packed = getattr(phys_state, "icon_turb_state", None)
    if packed is None or packed.shape[1] != NROWS:
        return forcing
    if geographic_winds:
        from legoesm.grids.cubed_sphere import rotate_winds_geo_to_grid

        shape = (*grid.lat.shape, u.shape[-1])
        u, v = rotate_winds_geo_to_grid(
            u.reshape(shape), v.reshape(shape), grid.angle[..., None])
    hdef2, hdiv = horizontal_deformation_divergence(u, v, grid)
    return {**(forcing or {}),
            ICON_TURB_KINEMATICS: (hdef2.reshape(-1, u.shape[-1]),
                                  hdiv.reshape(-1, v.shape[-1]))}


def _require_topography_for_land(has_land):
    if bool(has_land):
        raise ValueError("ICON turbulence requires host subgrid_topo_stddev over land")


def icon_turb_surface(cfg, grid, T_sfc, q_sfc, *, land_frac=None, forcing=None):
    """Prepare ICON's fixed geography and the host's current surface state."""
    forcing = {} if forcing is None else forcing
    ncol = T_sfc.size
    spacing = cfg.l_hori
    if spacing is None:
        # Standalone factories can receive their grid only at call time.
        area = getattr(grid, "grid_area", None)
        if area is None:
            raise ValueError("ICON turbulence requires host grid cell area")
        spacing = jnp.sqrt(jnp.mean(area))
    l_hori = jnp.broadcast_to(jnp.asarray(spacing), (ncol,))
    if land_frac is None:
        land_frac = getattr(grid, "land_frac", None)
    if land_frac is None:
        # V4: require declared surface geography on grids without land fraction.
        raise ValueError("ICON turbulence requires host land fraction")
    topo = getattr(grid, "subgrid_topo_stddev", None)
    if topo is None:
        # V4: ocean-only grids need no terrain field. Validate a traced mask
        # at execution time, as for the convection aquaplanet guard.
        if isinstance(land_frac, jax.core.Tracer):
            jax.debug.callback(_require_topography_for_land, jnp.any(land_frac > 0.))
        else:
            _require_topography_for_land(np.any(np.asarray(land_frac) > 0.))
    land_frac = jnp.broadcast_to(jnp.asarray(land_frac).reshape(-1), (ncol,))
    z0 = forcing.get("z0m_land")
    # V3: use the host surface-config roughness when z0m_land is unavailable.
    z0_land = cfg.surface.z0 if z0 is None else jnp.reshape(z0, (ncol,))
    z0_land = jnp.where(land_frac > 0., z0_land, cfg.surface.z0)
    # Y2 area-weights the host roughness by land fraction.
    z0 = (1. - land_frac) * cfg.surface.z0 + land_frac * z0_land
    ice = forcing.get("sea_ice_frac")
    if ice is None:
        raise ValueError("ICON turbulence requires host forcing['sea_ice_frac']")
    ice = jnp.broadcast_to(jnp.asarray(ice).reshape(-1), (ncol,))
    lat = getattr(grid, "latCell", None)
    if lat is None:
        lat = getattr(grid, "lat2d", None)
    if lat is None:
        lat = grid.lat
    lat_deg = jnp.abs(jnp.rad2deg(jnp.reshape(lat, (ncol,))))

    topo = jnp.zeros_like(land_frac) if topo is None else jnp.reshape(topo, (ncol,))
    pattern = _SSO_SCALE_M * jnp.maximum(
        _SSO_PATTERN_FLOOR, (topo - _SSO_OFFSET_M) / _SSO_SCALE_M) ** _SSO_PATTERN_EXP
    pattern = jnp.minimum(cfg.kernel.pat_len, pattern)
    l_pat = jnp.where(land_frac > 0.5, (l_hori * pattern) / (l_hori + pattern), 0.)
    # V3: use bare-land SAI where host ICON plant/urban inputs are unavailable.
    sai = land_frac * _SAI_BARE_LAND + (1. - land_frac) * _SAI_WATER
    surface = IconTurbSurface(
        T_sfc, q_sfc, z0, land_frac, ice, sai, l_pat,
        jnp.clip((_TROP_EDGE_DEG - lat_deg) / _TROP_RAMP_DEG, 0., 1.),
        jnp.clip((_INNER_TROP_EDGE_DEG - lat_deg) / _TROP_RAMP_DEG, 0., 1.),
    )
    return surface, l_hori


def icon_host_surface_flux(cfg, column, surface):
    """Use the same host surface law as the other turbulence kernels."""
    return surface_fluxes_at_lowest_level(
        column.u[:, -1], column.v[:, -1], column.temperature[:, -1],
        column.q_v[:, -1], surface.T_sfc, surface.q_sfc, column.rho[:, -1], cfg.surface,
        column.z_full[:, -1] - column.z_half[:, -1],
    )


def icon_turb_column_step(cfg, column, surface, carry, *, dt, l_hori, coord,
                          hdef2, hdiv, surface_flux=None):
    if surface_flux is None:
        surface_flux = icon_host_surface_flux(cfg, column, surface)
    _, _, _, lhflx, _ = surface_flux
    evap = surface_moisture_flux(cfg.surface, lhflx, surface.T_sfc)
    k1500m, kstart_cloud = icon_turb_reference_indices(coord)
    return icon_turb_turbulence(
        cfg.kernel, column, surface, carry, dt=dt, l_hori=l_hori,
        k1500m=k1500m, kstart_cloud=kstart_cloud, hdef2=hdef2, hdiv=hdiv,
        surface_flux=surface_flux, evap=evap, surface_config=cfg.surface,
    )


def _transfer(cfg, column, surface, carry, dt, l_hori, *, iini):
    # ICON passes the two bottom layers for surface transfer
    # (mo_nwp_phy_init.f90:1672–1713, mo_nwp_turbtrans_interface.f90:569–589).
    start = -2
    half_start = -3
    sfc_zeros = jnp.zeros_like(surface.T_sfc)
    sfc_ones = jnp.ones_like(surface.T_sfc)
    return turbtran(
        cfg, iini=iini, dt_tke=dt, l_pat=surface.l_pat, l_hori=l_hori,
        hhl=column.z_half[:, half_start:], fr_land=surface.land_frac,
        l_lake=jnp.zeros_like(sfc_zeros, dtype=bool),
        l_sice=None, sea_ice_frac=surface.sea_ice_frac,
        rlamh_fac=sfc_ones, gz0=constants.g * surface.z0,
        z0_waves=sfc_zeros, sai=surface.sai, t_g=surface.T_sfc,
        qv_s=surface.q_sfc, ps=column.p_half[:, -1],
        u=column.u[:, start:], v=column.v[:, start:],
        t=column.temperature[:, start:], qv=column.q_v[:, start:],
        qc=column.q_c[:, start:], epr=zexner(column.p_full[:, start:]),
        tcm=carry.tcm, tch=carry.tch, tvm=carry.tvm, tvh=carry.tvh,
        tfm=carry.tfm, tfh=carry.tfh, tfv=carry.tfv, tkr=carry.tkr,
        tke=carry.tke[:, half_start:, None], tkvm=carry.tkvm[:, half_start:],
        tkvh=carry.tkvh[:, half_start:], rcld=carry.rcld[:, half_start:],
        tketens=carry.tketens[:, half_start:], nprv=0, ntur=0,
        use_host_surface=True,
    )


def _diffusion(cfg, column, surface, carry, dt, l_hori, k1500m, *, iini, **step):
    # turbdiff overwrites both scratch arrays except for the unused top
    # pressure and density slots (oracle harness sentinel mask H2).
    return turbdiff(
        cfg, iini=iini, dt_var=dt, k1500m=k1500m, nprv=0, ntur=0,
        l_hori=l_hori, hhl=column.z_half, dp0=jnp.diff(column.p_half, axis=-1),
        gz0=constants.g * surface.z0, l_pat=surface.l_pat, t_g=surface.T_sfc,
        qv_s=surface.q_sfc, ps=column.p_half[:, -1], u=column.u, v=column.v,
        t=column.temperature, qv=column.q_v, qc=column.q_c, prs=column.p_full,
        rhoh=column.rho, rhon=jnp.zeros_like(column.z_half), epr=zexner(column.p_full),
        tvm=carry.tvm, tvh=carry.tvh, tfm=carry.tfm, tfh=carry.tfh,
        tke=carry.tke[..., None], tkvm=carry.tkvm, tkvh=carry.tkvh, rcld=carry.rcld,
        tketens=carry.tketens, zvari=jnp.zeros((*column.z_half.shape, 6), column.u.dtype),
        trop_mask=surface.trop_mask, innertrop_mask=surface.innertrop_mask, **step,
    )


def _with_transfer(carry, transfer, start):
    return carry._replace(
        tke=carry.tke.at[:, start:].set(transfer.tke[..., 0]),
        tkvm=carry.tkvm.at[:, start:].set(transfer.tkvm),
        tkvh=carry.tkvh.at[:, start:].set(transfer.tkvh),
        rcld=carry.rcld.at[:, start:].set(transfer.rcld),
        tcm=transfer.tcm, tch=transfer.tch, tvm=transfer.tvm, tvh=transfer.tvh,
        tfm=transfer.tfm, tfh=transfer.tfh, tfv=transfer.tfv, tkr=transfer.tkr,
    )


def initialize_icon_turb(cfg, initial: IconTurbInitialization):
    """C3: seed the initial atmospheric column with ICON's two init calls."""
    col, surface, l_hori, k1500m, dt = initial
    col, surface, l_hori = _working_column(col, surface, l_hori)
    packed = jnp.zeros(icon_turb_carry_shape(*col.temperature.shape), col.temperature.dtype)
    carry = unpack_icon_turb_carry(packed)
    transfer = _transfer(cfg, col, surface, carry, dt, l_hori, iini=1)
    carry = _with_transfer(carry, transfer, -3)
    diff = _diffusion(cfg, col, surface, carry, dt, l_hori, k1500m, iini=1)
    return pack_icon_turb_carry(carry._replace(
        tke=diff.tke[..., 0], tkvm=diff.tkvm, tkvh=diff.tkvh, rcld=diff.rcld,
    ))


def icon_half_level_kinematics(cfg, hdef2, hdiv, z_full, z_half, l_hori):
    """H3: interpolate deformation magnitude in height, then square.

    KNOWN DIFFERENCE: the existing positive-part relative width smooths
    sqrt around zero. Setting it to zero recovers the hard interpolation.
    The manufactured column in test_h3_smooth_gap changes by
    -3.321105639516246e-14 s^-2 at its interior face at the default width.
    Top and bottom scratch slots are unused by turbdiff.
    """
    # V1: use ICON's turbdiff shear floor as the H3 sqrt smoothing scale.
    scale = (cfg.vel_min / jnp.maximum(l_hori, cfg.tur_len)) ** 2
    magnitude = sqrt_rel(hdef2, scale[:, None], cfg.positive_part_rel_width)
    weight = (z_full[:, :-1] - z_half[:, 1:-1]) / (z_full[:, :-1] - z_full[:, 1:])

    def interpolate(field):
        return (1.0 - weight) * field[:, :-1] + weight * field[:, 1:]

    hdef2_half = interpolate(magnitude) ** 2
    return (jnp.pad(hdef2_half, ((0, 0), (1, 1))),
            jnp.pad(interpolate(hdiv), ((0, 0), (1, 1))))


def icon_turb_turbulence(cfg, column, surface, carry, *, dt, l_hori,
                         k1500m, kstart_cloud, hdef2, hdiv,
                         surface_flux, evap, surface_config=None):
    """Run turbdiff, conservative host vertdiff, and next-step turbtran.

    ``surface_flux`` is the host tuple ``(tau_x, tau_y, SH, LH, ustar)``.
    ``evap`` is the host's water flux in kg/m²/s; ``surface_config`` says how much
    of it left ice (``latent_enthalpy_correction``). TKE's SSO input is lagged
    in ``carry`` and is replaced by the GWD producer after turbulence.
    """
    tau_x, tau_y, shflx, lhflx, ustar = surface_flux
    column, surface, l_hori = _working_column(column, surface, l_hori)
    ncol, nlev = column.temperature.shape
    packed = require_icon_turb_carry(carry, ncol, nlev).astype(column.temperature.dtype)
    history = unpack_icon_turb_carry(packed)
    hdef2, hdiv = icon_half_level_kinematics(
        cfg, hdef2, hdiv, column.z_full, column.z_half, l_hori)
    ones = jnp.ones_like(surface.T_sfc)
    diff = _diffusion(
        cfg, column, surface, history, dt, l_hori, k1500m, iini=0,
        tkred_sfc=ones, tkred_sfc_h=ones, hdef2=hdef2, hdiv=hdiv,
        ut_sso=history.ut_sso, vt_sso=history.vt_sso,
        tket_hshr=jnp.zeros_like(column.z_half),
    )
    # The host credits vapour with its reference latent enthalpy. The tile
    # can charge a different latent heat per kg, so book the difference in
    # the heat equation with the host's existing enthalpy convention.
    heat_flux = shflx + latent_enthalpy_correction(lhflx, evap, surface_config)
    vert = host_vertdiff(cfg, column, diff, dt, k1500m, kstart_cloud,
                         shflx=heat_flux, evap=evap, tau_x=tau_x, tau_y=tau_y)
    # Clear the consumed SSO tendencies. The enabled GWD producer exclusively
    # fills the next-step rows. Without that producer the rows stay zero.
    history = history._replace(tke=diff.tke[..., 0], tkvm=diff.tkvm, tkvh=diff.tkvh,
                               rcld=diff.rcld, tketens=diff.tketens,
                               ut_sso=jnp.zeros_like(history.ut_sso),
                               vt_sso=jnp.zeros_like(history.vt_sso))
    updated = column._replace(
        u=column.u + dt * vert.du_dt, v=column.v + dt * vert.dv_dt,
        temperature=column.temperature + dt * vert.dT_dt,
        q_v=column.q_v + dt * vert.dq_v_dt, q_c=column.q_c + dt * vert.dq_c_dt,
    )
    transfer = _transfer(cfg, updated, surface, history, dt, l_hori, iini=0)
    output = TurbulenceOutput(
        du_dt=vert.du_dt, dv_dt=vert.dv_dt, dT_dt=vert.dT_dt,
        dq_v_dt=vert.dq_v_dt, dq_c_dt=vert.dq_c_dt,
        Km=0.5 * (diff.tkvm[:, :-1] + diff.tkvm[:, 1:]),
        Kh=0.5 * (diff.tkvh[:, :-1] + diff.tkvh[:, 1:]),
        shflx=shflx, lhflx=lhflx, evap_sfc=evap, ustar=ustar,
        h_pbl=diagnose_pbl_height(column.temperature, column.q_v, column.u, column.v,
                                 column.p_full, column.z_full - column.z_half[:, -1:]),
        sdss=diff.rcld,
    )
    return output, pack_icon_turb_carry(_with_transfer(history, transfer, -3)).astype(carry.dtype)
