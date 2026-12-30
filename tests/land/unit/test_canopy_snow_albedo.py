"""CLM5 big-leaf two-stream albedo (canopy over snow): closed form vs an
independent numerical solve of the two-stream ODEs.

The oracle integrates the Sellers (1985) / CLM5 tech-note two-stream equations

    -avmu dU/dx + b U - c1 D = d  exp(-K x)      (upward diffuse U)
     avmu dD/dx + b D - c1 U = f  exp(-K x)      (downward diffuse D)

over x in [0, VAI] by shooting (scipy ``solve_ivp``), with D(0) = 0 and
U(VAI) = a_g (D(VAI) + exp(-K VAI)) for a unit direct beam, and D(0) = 1,
no source, U(VAI) = a_g D(VAI) for unit diffuse; the albedo is U(0).  Only the
optical-parameter preamble (gdir, avmu, betad, betai, snow weighting) is shared
with the code under test, transcribed again here from CTSM SurfaceAlbedoMod.F90.
"""
import math

import jax
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from legoesm.land.canopy.radiative_transfer import clm5_two_stream, clm5_two_stream_albedo

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64,
                                reason="needs JAX_ENABLE_X64=1")


def _params(vai, fl, rl, tl, rs, ts, xl, cosz, fcs, oms):
    rho = max(rl * fl + rs * (1 - fl), 1e-6)
    tau = max(tl * fl + ts * (1 - fl), 1e-6)
    cz = max(cosz, 0.001)
    chil = min(max(xl, -0.4), 0.6)
    chil = 0.01 if abs(chil) <= 0.01 else chil
    phi1 = 0.5 - 0.633 * chil - 0.330 * chil ** 2
    phi2 = 0.877 * (1 - 2 * phi1)
    gdir = phi1 + phi2 * cz
    K = gdir / cz
    avmu = (1 - phi1 / phi2 * math.log((phi1 + phi2) / phi1)) / phi2
    t0 = max(gdir + phi2 * cz, 1e-6)
    t1 = phi1 * cz
    t2 = 1 - t1 / t0 * math.log((t1 + t0) / t1)
    oml = rho + tau
    asu = 0.5 * oml * gdir / t0 * t2
    bdl = (1 + avmu * K) / (oml * avmu * K) * asu
    bil = 0.5 * ((rho + tau) + (rho - tau) * ((1 + chil) / 2) ** 2) / oml
    om = (1 - fcs) * oml + fcs * oms
    bd = ((1 - fcs) * oml * bdl + fcs * oms * 0.5) / om
    bi = ((1 - fcs) * oml * bil + fcs * oms * 0.5) / om
    b = 1 - om + om * bi
    c1 = om * bi
    return K, avmu, b, c1, avmu * K * om * bd, avmu * K * om * (1 - bd)


def _oracle(vai, fl, rl, tl, rs, ts, xl, cosz, ag, fcs=0.0, oms=0.0):
    K, mu, b, c1, d, f = _params(vai, fl, rl, tl, rs, ts, xl, cosz, fcs, oms)

    def run(U0, D0, beam):
        def rhs(x, y):
            s = math.exp(-K * x) if beam else 0.0
            U, D = y
            return [(b * U - c1 * D - d * s) / mu, (c1 * U - b * D + f * s) / mu]
        r = solve_ivp(rhs, (0.0, vai), [U0, D0], method="DOP853",
                      rtol=1e-12, atol=1e-14)
        U, D = r.y[:, -1]
        return U - ag * (D + (math.exp(-K * vai) if beam else 0.0))

    out = []
    for beam, D0 in ((True, 0.0), (False, 1.0)):
        r0, r1 = run(0.0, D0, beam), run(1.0, D0, beam)
        out.append(-r0 / (r1 - r0))       # residual is linear in U(0)
    return out


# (vai, f_leaf, rhol, taul, rhos, taus, xl, cosz, ground, fcansno, omega_snow)
CASES = [
    (1.95, 0.77, 0.07, 0.05, 0.16, 0.001, 0.01, 0.15, 0.75, 0.0, 0.8),   # NET boreal vis, Dec
    (1.95, 0.77, 0.35, 0.10, 0.39, 0.001, 0.01, 0.30, 0.75, 0.0, 0.4),   # NET boreal nir
    (0.55, 0.0, 0.07, 0.05, 0.16, 0.001, 0.01, 0.20, 0.70, 0.0, 0.8),    # larch, stems only
    (0.32, 0.06, 0.35, 0.34, 0.53, 0.25, -0.30, 0.50, 0.60, 0.0, 0.4),   # grass stems nir
    (4.5, 0.9, 0.10, 0.05, 0.16, 0.001, 0.25, 0.70, 0.12, 0.0, 0.8),     # dense broadleaf, snow-free
    (1.95, 0.77, 0.07, 0.05, 0.16, 0.001, 0.01, 0.15, 0.75, 0.6, 0.8),   # snowy canopy
    (1.95, 0.77, 0.35, 0.10, 0.39, 0.001, 0.01, 0.15, 0.75, 1.0, 0.4),   # fully snowy canopy
]


@pytest.mark.parametrize("case", CASES)
def test_closed_form_matches_ode_solve(case):
    vai, fl, rl, tl, rs, ts, xl, cz, ag, fcs, oms = case
    albd, albi = clm5_two_stream_albedo(
        np.array([vai]), np.array([fl]), rl, tl, rs, ts, xl, np.array([cz]),
        np.array([ag]), fcansno=fcs, omega_snow=oms)
    od, oi = _oracle(vai, fl, rl, tl, rs, ts, xl, cz, ag, fcs, oms)
    np.testing.assert_allclose(float(albd[0]), od, rtol=1e-8)
    np.testing.assert_allclose(float(albi[0]), oi, rtol=1e-8)
    assert 0.0 < float(albd[0]) < 1.0 and 0.0 < float(albi[0]) < 1.0



# Reference values from EXECUTING the verbatim CTSM 5.1 SurfaceAlbedoMod.F90
# lines 823-824 and 830-831 (leaf/stem weighting), 1320-1338 and 1381-1518
# (TwoStream albedo), gfortran, one patch, snowveg on; harness
# scripts/validate/ctsm_twostream_oracle.F90 + ..._cases.txt (same rows).
# (elai, esai, xl, coszen, fcansno, rhol_v, rhol_n, taul_v, taul_n, rhos_v,
#  rhos_n, taus_v, taus_n, ground_v, ground_n)
#   -> (albd_vis, albi_vis, albd_nir, albi_nir)
FORTRAN = [
    ((1.51, 0.44, 0.01, 0.15, 0.0, 0.07, 0.35, 0.05, 0.10, 0.16, 0.39, 0.001, 0.001, 0.75, 0.75),
     (4.9571345752056475E-02, 5.6454576426496553E-02, 2.0106690286741402E-01, 1.9064478753149044E-01)),
    ((1.51, 0.44, 0.01, 0.30, 0.0, 0.07, 0.35, 0.05, 0.10, 0.16, 0.39, 0.001, 0.001, 0.75, 0.75),
     (4.5675123851123364E-02, 5.6454576426496553E-02, 1.7783639559774189E-01, 1.9064478753149044E-01)),
    ((0.0, 0.55, 0.01, 0.20, 0.0, 0.07, 0.35, 0.05, 0.10, 0.16, 0.39, 0.001, 0.001, 0.70, 0.70),
     (1.7638087673267722E-01, 2.8977285821363896E-01, 2.9778662086858310E-01, 3.8278231839045324E-01)),
    ((0.02, 0.30, -0.30, 0.50, 0.0, 0.11, 0.35, 0.05, 0.34, 0.31, 0.53, 0.12, 0.25, 0.60, 0.60),
     (4.2661468988808698E-01, 4.3671772638670370E-01, 5.3889559077522131E-01, 5.4539470544492241E-01)),
    ((4.05, 0.45, 0.25, 0.70, 0.0, 0.10, 0.45, 0.05, 0.25, 0.16, 0.39, 0.001, 0.001, 0.12, 0.12),
     (3.3187318412708881E-02, 4.6809060320339449E-02, 2.2980739802767661E-01, 2.8796786798139012E-01)),
    ((1.51, 0.44, 0.01, 0.15, 0.6, 0.07, 0.35, 0.05, 0.10, 0.16, 0.39, 0.001, 0.001, 0.75, 0.75),
     (2.7566303715402962E-01, 2.3148597887500627E-01, 1.9517975684778313E-01, 1.7209337143057937E-01)),
    ((1.51, 0.44, 0.01, 0.15, 1.0, 0.07, 0.35, 0.05, 0.10, 0.16, 0.39, 0.001, 0.001, 0.75, 0.75),
     (5.2617930981239891E-01, 4.5614119854441160E-01, 1.9167008254406520E-01, 1.5969733826126509E-01)),
    ((0.30, 0.40, -0.30, 0.05, 0.0, 0.11, 0.35, 0.05, 0.34, 0.31, 0.53, 0.12, 0.25, 0.65, 0.55),
     (1.8782200761871046E-01, 2.9159566439368728E-01, 5.0751217169742657E-01, 4.4765209618737845E-01)),
]


# The absorbed light of the same cases (same program), per band (visible, near infrared):
# of a unit of direct light the shares of sunlit leaves, shaded leaves and ground, then of
# a unit of diffuse light.
FORTRAN_ABSORBED = [
    ((8.8406060007646536E-01, 6.1880969825471754E-02, 4.4870843460064116E-03,
      2.2029834200911583E-01, 6.8228226386551283E-01, 4.0964817698874889E-02),
     (6.0155980562359468E-01, 1.7702932218600176E-01, 2.0343969322989562E-02,
      1.6776248407684041E-01, 5.8127863169520633E-01, 6.0314096696462767E-02)),
    ((8.6546428945525056E-01, 7.3505321944110302E-02, 1.5355264749515866E-02,
      3.6391288920346765E-01, 5.3866771667116098E-01, 4.0964817698874889E-02),
     (6.1354405112478561E-01, 1.7299344656540361E-01, 3.5626106712068929E-02,
      2.8464084028804376E-01, 4.6440027548400292E-01, 6.0314096696462767E-02)),
    ((6.7924896282903613E-01, 5.0582840562045206E-02, 9.3787319876241448E-02,
      2.9469741468308774E-01, 2.3216886592098374E-01, 1.8336086118228956E-01),
     (5.1975770647254971E-01, 6.0374210103267378E-02, 1.2208146255559983E-01,
      2.3218807669318248E-01, 1.8402273656945350E-01, 2.0100686834691076E-01)),
    ((2.3922942933546887E-01, 1.3511043414272395E-02, 3.2064483736217181E-01,
      2.0275724286061736E-01, 3.4936084364395326E-02, 3.2558894638828362E-01),
     (9.9313730560278785E-02, 6.5316445062306994E-03, 3.5525903415826920E-01,
      8.4624249149840958E-02, 1.4622130838617964E-02, 3.5535891456661867E-01)),
    ((8.6395933893709509E-01, 7.0213159263760594E-02, 3.2640183386435484E-02,
      5.2983605511421228E-01, 4.1199024080823743E-01, 1.1364643757210757E-02),
     (4.4465750859303588E-01, 2.3854722349011370E-01, 8.6987869889173869E-02,
      3.1581453383659247E-01, 3.4530866648877573E-01, 5.0908931693241663E-02)),
    ((5.0927647839197943E-01, 1.8814071081278283E-01, 2.6919773641208160E-02,
      1.4800608571363100E-01, 5.4764263931732371E-01, 7.2865296094039078E-02),
     (6.2192815365241350E-01, 1.6472534457968901E-01, 1.8166744920114403E-02,
      1.7170211384568695E-01, 5.9636421736245993E-01, 5.9840297361273720E-02)),
    ((2.3454264612665177E-01, 1.7494488524942453E-01, 6.4333158811524793E-02,
      7.9755719687625182E-02, 3.4336339083829781E-01, 1.2073969092966538E-01),
     (6.3546263276510928E-01, 1.5611480080372964E-01, 1.6752483887095947E-02,
      1.7424645389549873E-01, 6.0647132150894623E-01, 5.9584886334289891E-02)),
    ((6.9561919857147581E-01, 7.8139504542744542E-02, 3.8419289267069147E-02,
      6.1282884030435636E-02, 4.3602170542698432E-01, 2.1109974614889279E-01),
     (2.6869026003115209E-01, 8.0377435866381741E-02, 1.4342013240503956E-01,
      2.6168222689469771E-02, 1.9054955885771635E-01, 3.3563012226543543E-01)),
]


@pytest.mark.parametrize("inp,ref,absorbed", [(*a, b) for a, b in zip(FORTRAN, FORTRAN_ABSORBED)])
def test_matches_executed_ctsm_fortran(inp, ref, absorbed):
    el, es, xl, cz, fcs, rlv, rln, tlv, tln, rsv, rsn, tsv, tsn, gv, gn = inp
    vai = el + es
    got = []
    for rl, tl, rs, ts, g, oms, want in ((rlv, tlv, rsv, tsv, gv, 0.8, absorbed[0]),
                                         (rln, tln, rsn, tsn, gn, 0.4, absorbed[1])):
        args = (np.array([vai]), np.array([el / max(vai, 1e-6)]), rl, tl, rs, ts, xl,
                np.array([cz]), np.array([g]))
        albd, albi = clm5_two_stream_albedo(*args, fcansno=fcs, omega_snow=oms)
        got += [float(albd[0]), float(albi[0])]
        beam, diffuse = clm5_two_stream(*args, fcansno=fcs, omega_snow=oms)
        np.testing.assert_allclose([float(x[0]) for x in (*beam[1:], *diffuse[1:])], want, rtol=1e-9)
    np.testing.assert_allclose(got, ref, rtol=1e-12)

def test_no_canopy_is_the_ground():
    ag = np.array([0.73, 0.2])
    albd, albi = clm5_two_stream_albedo(
        np.zeros(2), np.zeros(2), 0.07, 0.05, 0.16, 0.001, 0.01,
        np.array([0.2, 0.2]), ag)
    np.testing.assert_array_equal(np.asarray(albd), ag)
    np.testing.assert_array_equal(np.asarray(albi), ag)


def test_canopy_hides_bright_ground():
    """More plant area over snow -> darker column (diffuse and beam)."""
    vai = np.array([0.1, 0.5, 1.0, 2.0, 4.0])
    n = vai.size
    albd, albi = clm5_two_stream_albedo(
        vai, np.full(n, 0.8), 0.07, 0.05, 0.16, 0.001, 0.01,
        np.full(n, 0.2), np.full(n, 0.8))
    assert np.all(np.diff(np.asarray(albd)) < 0)
    assert np.all(np.diff(np.asarray(albi)) < 0)
    assert float(albi[-1]) < 0.15


def test_diffuse_albedo_does_not_depend_on_sun_angle():
    """The diffuse column albedo carries no zenith dependence (only the beam
    one does), so the diffuse-only masking needs no sun angle."""
    cz = np.array([0.05, 0.2, 0.6, 1.0])
    _, albi = clm5_two_stream_albedo(
        np.full(4, 1.9), np.full(4, 0.77), 0.35, 0.10, 0.39, 0.001, 0.01, cz,
        np.full(4, 0.7))
    np.testing.assert_allclose(np.asarray(albi), float(albi[0]), rtol=1e-13)


# ---- the delta form and the land step -------------------------------------
from legoesm.land.canopy.radiative_transfer import canopy_masked_snow_albedo  # noqa: E402


def _masked(alb_sf, alb_sn, **kw):
    a = dict(band=0, LAI=np.array([1.51]), SAI=np.array([0.44]),
             htop=np.array([16.4]), hbot=np.array([8.2]),
             pft_index=np.array([2.0]),
             snow_depth=np.array([0.3]), cosz=np.array([0.3]),
             f_diffuse=np.array([1.0]))
    a.update(kw)
    return float(canopy_masked_snow_albedo(np.array([alb_sf]), np.array([alb_sn]), **a)[0])


def test_delta_form_limits_are_exact():
    # no snow: the snow-free albedo, bit for bit
    assert _masked(0.11, 0.11, snow_depth=np.array([0.0])) == 0.11
    # no plant area (bare / glacier / fully buried): the unmasked snowy value
    assert _masked(0.11, 0.74, LAI=np.array([0.0]), SAI=np.array([0.0])) == 0.74
    # grass (PFT 13, 0.5 m) under 0.5 m of snow is buried -> unmasked
    # (CLM5: 0.2 m of snow bury grasses): no exposed area
    # left, so the column is the plain snowy ground (CTSM non-vegetated filter)
    v = _masked(0.11, 0.74, pft_index=np.array([13.0]), htop=np.array([0.5]),
                hbot=np.array([0.0]), LAI=np.array([0.3]), SAI=np.array([0.4]),
                snow_depth=np.array([0.5]))
    assert v == 0.74
    # half-buried grass (0.1 m of snow): masked, darker than the bare snow
    h = _masked(0.11, 0.74, pft_index=np.array([13.0]), htop=np.array([0.5]),
                hbot=np.array([0.0]), LAI=np.array([0.3]), SAI=np.array([0.4]),
                snow_depth=np.array([0.1]))
    assert 0.3 < h < 0.74, h


def _two_stream(pft, lai, sai, ground, band, cz, f_dif):
    xl, rhol, taul, rhos, taus = rt._clm5_pft_optics()
    d, i = clm5_two_stream_albedo(lai + sai, lai / (lai + sai), rhol[pft, band], taul[pft, band],
                                  rhos[pft, band], taus[pft, band], xl[pft], cz, ground)
    return f_dif * float(i) + (1.0 - f_dif) * float(d)


def test_column_albedo_is_the_two_stream_over_the_ground():
    """The value of the function checked above against CTSM's Fortran, for the
    step's mix of light; no plants, or plants under the snow: the ground bit for
    bit; finite at night."""
    def col(ground, band=0, lai=1.51, sai=0.44, top=16.4, bot=8.2, pft=2, depth=0.0, cz=0.3):
        return float(rt.canopy_column_albedo(*(np.array([v]) for v in (ground,)), band, *(
            np.array([float(v)]) for v in (lai, sai, top, bot, pft, depth, cz, 0.25)))[0])
    for band, soil in ((0, 0.11), (1, 0.22)):
        np.testing.assert_allclose(col(soil, band), _two_stream(2, 1.51, 0.44, soil, band, 0.3, 0.25),
                                   rtol=1e-13)
    assert col(0.17, lai=0.0, sai=0.0) == 0.17
    assert col(0.74, lai=0.3, sai=0.4, top=0.5, bot=0.0, pft=13, depth=0.5) == 0.74
    assert np.isfinite(col(0.11, cz=0.0))


def test_boreal_forest_hides_snow():
    """Needleleaf evergreen boreal in December over deep snow: the unmasked
    0.74 drops to the dark canopy (bare-branch bound, no canopy snow)."""
    vis = _masked(0.06, 0.74)
    nir = _masked(0.12, 0.74, band=1)
    assert 0.0 < vis < 0.15 and 0.05 < nir < 0.35, (vis, nir)
    # larch in winter: stems only, still masks part of the snow
    larch = _masked(0.06, 0.74, LAI=np.array([0.0]), SAI=np.array([0.55]),
                    pft_index=np.array([3.0]))
    assert vis < larch < 0.6, larch


# ---- land step: absorbed == exported, switch off untouched ------------------
import jax.numpy as jnp  # noqa: E402

from legoesm.core.coupling_fields import AtmToSurface  # noqa: E402
from legoesm.land.boundary_data.gap_fill import bare_canopy_params  # noqa: E402
from legoesm.land.canopy import radiative_transfer as rt  # noqa: E402
from legoesm.land.multilayer_land import (  # noqa: E402
    MultiLayerLandConfig, init_multilayer_land_state,
    step_multilayer_land_with_diagnostics)
from legoesm.land.surface_scheme import TwoLeafCanopyConfig  # noqa: E402

NCOL, SW = 4, 300.0


def _forcing(sw=SW):
    n = NCOL
    return AtmToSurface(
        sw_down=jnp.full(n, sw), lw_down=jnp.full(n, 250.0),
        precip_total=jnp.zeros(n), precip_snow=jnp.zeros(n),
        T_lowest=jnp.full(n, 268.0), q_lowest=jnp.full(n, 0.002),
        u_lowest=jnp.full(n, 5.0), v_lowest=jnp.full(n, 2.0),
        p_lowest=jnp.full(n, 95000.0), p_surface=jnp.full(n, 100000.0),
        rho_lowest=jnp.full(n, 1.2), cos_zenith=jnp.full(n, 0.5),
        co2_ppmv=jnp.full(n, 400.0), has_radiation=jnp.ones(n),
        has_precipitation=jnp.ones(n))


# shares of the columns' types: forest (2) with a third of grass (13), or bare
MIX = {2: (0.6, 1.5, 0.44, 16.0, 8.0), 13: (0.3, 0.8, 0.2, 0.5, 0.0), 0: (0.1, 0.0, 0.0, 0.1, 0.0)}


def _plant_mix():
    m = np.zeros((NCOL, 17, 5))
    for p, v in MIX.items():
        m[[0, 1, 3], p] = v
    m[2, 0, 0] = 1.0
    return jnp.asarray(m)


def _step(masking, sw=SW, two_stream=False, by_band=False, forcing=None, **params):
    cfg = MultiLayerLandConfig(snow_albedo_feedback=True,
                               surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=False),
                               canopy_snow_masking=masking,
                               canopy_two_stream_albedo=two_stream,
                               albedo_by_band=by_band)
    state = init_multilayer_land_state(NCOL, cfg, T_init=265.0)
    # forest no snow / forest deep snow / bare deep snow / forest thin snow
    state = state._replace(snow_depth=jnp.asarray([0.0, 200.0, 200.0, 5.0]),
                           snow_age=jnp.full(NCOL, 2.0 * 86400.0))
    lp = bare_canopy_params(NCOL, canopy_structure=True)._replace(
        LAI=jnp.asarray([1.5, 1.5, 0.0, 1.5]), SAI_dom=jnp.asarray([0.44, 0.44, 0.0, 0.44]),
        hc=jnp.full(NCOL, 16.0), hbot_dom=jnp.full(NCOL, 8.0),
        pft_dom=jnp.asarray([2.0, 2.0, 0.0, 2.0]),
        ALB_VIS=jnp.full(NCOL, 0.06), ALB_NIR=jnp.full(NCOL, 0.12), **params)
    new, resp, _, sfc = step_multilayer_land_with_diagnostics(
        state, _forcing(sw) if forcing is None else forcing, cfg, 1.0, 600.0,
        lat=jnp.full(NCOL, 1.1), land_params=lp)
    _step.n_held, _step.new = int(np.asarray(sfc.n_held).sum()), new
    _step.bands = None if resp.albedo_bands is None else np.asarray(resp.albedo_bands)
    return np.asarray(resp.albedo), np.asarray(sfc.sw_net)


def test_land_step_at_night_is_finite():
    """No sunlight: the beam/diffuse split is 0/0, so the exported albedo must
    fall back to the diffuse value, not NaN (it feeds the next radiation call)."""
    a_on, _ = _step(True, sw=0.0)
    # a NaN would be contained by the land step (column held, albedo replaced
    # by the 0.2 fallback): so test that nothing was held and the value is
    # the masked diffuse one, not the fallback
    assert _step.n_held == 0
    assert np.all(np.isfinite(a_on)), a_on
    assert 0.05 < a_on[1] < 0.18, a_on


def test_land_step_switch_on_masks_forest_snow_only():
    a_off, sw_off = _step(False)
    a_on, sw_on = _step(True)
    # snow-free forest and snowy bare ground: identical, bit for bit
    assert a_on[0] == a_off[0] and a_on[2] == a_off[2]
    assert sw_on[0] == sw_off[0] and sw_on[2] == sw_off[2]
    # deep-snow forest: unmasked ~0.7, masked dark canopy
    assert a_off[1] > 0.6 and a_on[1] < 0.2, (a_off[1], a_on[1])
    assert a_on[3] < a_off[3]
    # absorbed SW = (1 - masked broadband on the PRE-step state) * SW: the canopy
    # RT absorbed with exactly the masked bands
    np.testing.assert_allclose(sw_on, (1.0 - _pre_step_masked()) * SW, rtol=1e-9)


def test_land_step_counts_every_plant_type():
    """The switch: absorption and export are the area mean of the types' two-stream
    over the same soil (snow-free column, built here type by type); snow between
    the trees shows (brighter than the dominant tree alone); the bare column stays
    bit for bit; refused without the masking or without the types."""
    a_off, sw_off = _step(True)
    a_on, sw_on = _step(True, two_stream=True, plant_types=_plant_mix())
    assert a_on[2] == a_off[2] and sw_on[2] == sw_off[2]
    assert a_on[1] > a_off[1] + 0.05, (a_on[1], a_off[1])
    cz = jnp.full(1, 0.5)
    pd, pf, nd, nf, _ = (float(x[0]) for x in rt.split_sw_components(jnp.full(1, SW), cz))
    want = [sum(v[0] * (g if v[1] + v[2] == 0 else _two_stream(p, v[1], v[2], g, b, 0.5, f))
                for p, v in MIX.items())
            for b, g, f in ((0, 0.06, pf / (pd + pf)), (1, 0.12, nf / (nd + nf)))]
    want = float(rt.broadband_albedo(*want))
    np.testing.assert_allclose(a_on[0], want, rtol=1e-12)
    np.testing.assert_allclose(sw_on[0], (1.0 - want) * SW, rtol=1e-9)
    night, _ = _step(True, sw=0.0, two_stream=True, plant_types=_plant_mix())
    assert _step.n_held == 0 and np.all(np.isfinite(night)) and 0.02 < night[0] < 0.3, night
    with pytest.raises(ValueError, match="canopy_two_stream_albedo"):
        _step(False, two_stream=True, plant_types=_plant_mix())
    with pytest.raises(ValueError, match="plant_types"):
        _step(True, two_stream=True)


def test_land_step_exports_the_bands_apart():
    """``albedo_by_band``: the four are the two-stream albedo for visible and
    near-infrared, beam and diffuse light; an ice sheet takes its own snow's, at the
    soil temperature 0.25 m down; a held column keeps those of the state it goes back
    to; the broadband albedo of the others and what the land absorbs of a given
    sunlight do not change."""
    from legoesm.surface_albedo import ice_sheet_band_albedo
    ice = jnp.asarray([0.0, 0.0, 1.0, 0.0])
    kw = dict(two_stream=True, plant_types=_plant_mix(), ice_sheet=ice)
    got = _forcing()._replace(sw_net=jnp.full(NCOL, 0.7 * SW))
    a_off, sw_off = _step(True, forcing=got, **kw)
    assert _step.bands is None
    a, sw_on = _step(True, forcing=got, by_band=True, **kw)
    np.testing.assert_allclose(a[[0, 1, 3]], a_off[[0, 1, 3]], rtol=1e-12)
    np.testing.assert_allclose(sw_on, sw_off, rtol=1e-12)
    np.testing.assert_allclose(sw_on, 0.7 * SW, rtol=1e-9)
    want = [sum(v[0] * (g if v[1] + v[2] == 0 else _two_stream(p, v[1], v[2], g, b, 0.5, f))
                for p, v in MIX.items())
            for b, g in ((0, 0.06), (1, 0.12)) for f in (0.0, 1.0)]
    np.testing.assert_allclose(_step.bands[0], want, rtol=1e-12)
    from legoesm.land.soil_grid import make_soil_grid
    z = np.asarray(make_soil_grid(MultiLayerLandConfig().soil_grid).z_interface)
    k = int(np.searchsorted(z, 0.25)) - 1
    assert z[k] < 0.25 < z[k + 1]
    np.testing.assert_allclose(_step.bands[2], [
        float(ice_sheet_band_albedo(b, 0.5, _step.new.T_soil[2, k], f))
        for b in (0, 1) for f in (0.0, 1.0)], rtol=1e-6)
    _step(True, forcing=got._replace(T_lowest=got.T_lowest.at[0].set(jnp.nan)), by_band=True, **kw)
    assert _step.n_held == 1
    np.testing.assert_allclose(_step.bands[0], want, rtol=1e-12)
    with pytest.raises(ValueError, match="albedo_by_band"):
        _step(True, by_band=True)


def test_ice_sheet_brightness_is_the_originals():
    """Antarctic means of CESM 2.1's 1979 land output (beam and diffuse light together,
    0.44 and 0.21 of it diffuse) by ground temperature [C] and cosine of the sun's
    height: (visible, near infrared)."""
    from legoesm import constants
    from legoesm.surface_albedo import ice_sheet_band_albedo
    for T, mu, want in ((-45.0, 0.25, (0.981, 0.722)), (-26.0, 0.45, (0.977, 0.682)),
                        (-12.5, 0.45, (0.971, 0.653))):
        for band in (0, 1):
            got = ice_sheet_band_albedo(band, mu, constants.T_freeze + T, (0.44, 0.21)[band])
            assert abs(float(got) - want[band]) < 0.012
    f = lambda T: ice_sheet_band_albedo(1, 0.4, T, 0.2)  # noqa: E731
    assert -0.02 < float(jax.grad(f)(260.0)) < 0.0
    # snow is no warmer than 0 C, whatever the ground's temperature
    assert float(f(300.0)) == float(f(constants.T_freeze + 0.6)) > 0.5


def _pre_step_masked():
    from legoesm import constants
    from legoesm.land.multilayer_land import compute_land_albedo
    from legoesm.surface_albedo import LandAlbedoConfig, snow_cover_fraction
    la = LandAlbedoConfig()
    swe = jnp.asarray([0.0, 200.0, 200.0, 5.0])
    age = jnp.full(NCOL, 2.0 * 86400.0)
    lai, sai = jnp.asarray([1.5, 1.5, 0.0, 1.5]), jnp.asarray([0.44, 0.44, 0.0, 0.44])
    pft = jnp.asarray([2.0, 2.0, 0.0, 2.0])
    cz = jnp.full(NCOL, 0.5)
    pd, pf, nd, nf, _ = rt.split_sw_components(jnp.full(NCOL, SW), cz)
    f_dif = (pf / (pd + pf), nf / (nd + nf))
    out = []
    for ib, a in ((0, 0.06), (1, 0.12)):
        base = jnp.full(NCOL, a)
        snowy = compute_land_albedo(jnp.full(NCOL, 1.1), swe, age, la, base_albedo=base)
        out.append(canopy_masked_snow_albedo(
            base, snowy, ib, lai, sai, jnp.full(NCOL, 16.0), jnp.full(NCOL, 8.0),
            pft, swe / constants.rho_snow_land / jnp.maximum(snow_cover_fraction(swe, la), 1e-9),
            cz, f_dif[ib]))
    return np.asarray(rt.broadband_albedo(*out))


def test_switch_without_canopy_structure_raises():
    cfg = MultiLayerLandConfig(snow_albedo_feedback=True,
                               surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=False),
                               canopy_snow_masking=True)
    state = init_multilayer_land_state(NCOL, cfg, T_init=265.0)
    lp = bare_canopy_params(NCOL)
    with pytest.raises(ValueError, match="SAI_dom"):
        step_multilayer_land_with_diagnostics(
            state, _forcing(), cfg, 1.0, 600.0, lat=jnp.full(NCOL, 1.1),
            land_params=lp)


def test_switch_on_other_scheme_raises():
    from legoesm.land.surface_scheme import SimpleSEBConfig
    cfg = MultiLayerLandConfig(snow_albedo_feedback=True, canopy_snow_masking=True,
                               surface_scheme=SimpleSEBConfig())
    state = init_multilayer_land_state(NCOL, cfg, T_init=265.0)
    with pytest.raises(ValueError, match="canopy_snow_masking"):
        step_multilayer_land_with_diagnostics(
            state, _forcing(), cfg, 1.0, 600.0, lat=jnp.full(NCOL, 1.1))


def test_beam_blend_and_night_are_finite():
    """Beam light at low sun sees a darker sparse canopy than diffuse light; at
    night (no light) the diffuse value is used and nothing is NaN."""
    kw = dict(LAI=np.array([0.0]), SAI=np.array([0.55]), pft_index=np.array([3.0]),
              cosz=np.array([0.2]))
    beam = _masked(0.06, 0.74, f_diffuse=np.array([0.0]), **kw)
    diff = _masked(0.06, 0.74, f_diffuse=np.array([1.0]), **kw)
    half = _masked(0.06, 0.74, f_diffuse=np.array([0.5]), **kw)
    assert beam < diff and abs(half - 0.5 * (beam + diff)) < 1e-12
    night = _masked(0.06, 0.74, f_diffuse=np.array([1.0]),
                    **{**kw, "cosz": np.array([0.0])})
    assert np.isfinite(night) and night == diff


@pytest.mark.parametrize("column", [False, True])
def test_gradients_finite_including_no_canopy_and_night(column):
    """Reverse-mode gradients stay finite on the masked branch, at VAI = 0
    (where() branch) and at night (cosz = 0, diffuse only)."""
    def f(lai, sai, snowy, depth, cz):
        rest = (0, lai, sai, jnp.full(4, 16.0), jnp.full(4, 8.0),
                jnp.asarray([2.0, 2.0, 13.0, 3.0]), depth, cz,
                jnp.asarray([0.3, 1.0, 0.5, 0.0]))
        return jnp.sum(rt.canopy_column_albedo(snowy, *rest) if column else
                       canopy_masked_snow_albedo(jnp.full(4, 0.06), snowy, *rest))
    args = (jnp.asarray([1.5, 0.0, 0.3, 0.0]), jnp.asarray([0.44, 0.0, 0.4, 0.06]),
            jnp.full(4, 0.74), jnp.asarray([0.3, 0.3, 0.2, 0.1]),
            jnp.asarray([0.3, 0.0, 0.5, 0.2]))
    g = jax.grad(f, argnums=(0, 1, 2, 3, 4))(*args)
    for gi in g:
        assert np.all(np.isfinite(np.asarray(gi))), g
    # snowier ground -> brighter column wherever the snow shows (d/d snowy > 0)
    assert np.all(np.asarray(g[2]) > 0.0)


def _boreal_gsd():
    """2 columns: needleleaf evergreen boreal (dominant, 70%) + grass, and an
    uncovered column (gap-filled bare)."""
    from legoesm.land.global_surface_data import (
        GlobalSurfaceData, GlobalSurfaceDataConfig)
    from legoesm.land.surface_params import CLM5_PFT_NAMES, N_PFT_CLM5
    nb = CLM5_PFT_NAMES.index("needleleaf_evergreen_boreal")
    gr = CLM5_PFT_NAMES.index("c3_arctic_grass")
    ncol, npft = 2, N_PFT_CLM5
    pft = np.zeros((1, ncol, npft))
    pft[0, 0, nb], pft[0, 0, gr] = 0.7, 0.3
    m = lambda a, b: np.broadcast_to(np.where(np.arange(npft) == nb, a,
                                              np.where(np.arange(npft) == gr, b, 0.0)),
                                     (12, ncol, npft)).copy()
    z = np.zeros((ncol, 4))
    return nb, GlobalSurfaceData(
        sand_frac=jnp.asarray(np.full((ncol, 4), 0.4)),
        clay_frac=jnp.asarray(np.full((ncol, 4), 0.2)),
        organic=jnp.asarray(z), bulk_density=jnp.asarray(z),
        soil_color=jnp.asarray(np.array([5, 5])), cell_area=jnp.ones(ncol),
        years=jnp.asarray(np.array([2000.0])),
        f_land=jnp.ones((1, ncol)), f_lake=jnp.zeros((1, ncol)),
        f_glacier=jnp.zeros((1, ncol)), pft_frac=jnp.asarray(pft),
        months=jnp.arange(12.0),
        lai_monthly=jnp.asarray(m(1.5, 0.1)), sai_monthly=jnp.asarray(m(0.44, 0.3)),
        htop_monthly=jnp.asarray(m(16.0, 0.5)), hbot_monthly=jnp.asarray(m(8.0, 0.0)),
        config=GlobalSurfaceDataConfig())


def test_builders_carry_dominant_pft_structure():
    """Both the start-of-run builder and the per-step updater (the MPAS lane)
    hand the land step the DOMINANT plant's stem area, canopy bottom and type."""
    from legoesm.land.boundary_data.builders import build_canopy_params
    from legoesm.land.boundary_data.step_updater import make_step_land_params_updater
    from legoesm.land.canopy import CanopyConfig
    nb, gsd = _boreal_gsd()
    theta = jnp.asarray([0.28, 0.28])
    lp_b = build_canopy_params(gsd, 350.0, theta)
    lp_u, _ = make_step_land_params_updater(gsd, CanopyConfig())(
        theta, jnp.asarray(350.0), jnp.asarray(2000.0))
    for lp in (lp_b, lp_u):
        np.testing.assert_allclose(np.asarray(lp.SAI_dom)[0], 0.44, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(lp.hbot_dom)[0], 8.0, rtol=1e-12)
        assert float(np.asarray(lp.pft_dom)[0]) == float(nb)
        # uncovered column: bare (no stems, so the snow is never masked)
        assert float(np.asarray(lp.SAI_dom)[1]) == 0.0


def test_updater_carries_every_plant_type():
    """Shares, areas and heights of all types on request (no cover given, or a
    column the surface file misses: bare ground only), the same after slicing; not
    built otherwise."""
    from legoesm.land.boundary_data.step_updater import (
        apply_canopy_updater, make_step_land_params_updater, precompute_canopy_updater,
        slice_canopy_updater)
    from legoesm.land.canopy import CanopyConfig
    nb, gsd = _boreal_gsd()
    at = (jnp.asarray([0.28, 0.28]), jnp.asarray(350.0), jnp.asarray(2000.0))
    assert make_step_land_params_updater(gsd, CanopyConfig())(*at)[0].plant_types is None
    m = np.asarray(make_step_land_params_updater(gsd, CanopyConfig(), plant_types=True)(*at)[0].plant_types)
    assert m.shape == (2, 17, 5)
    np.testing.assert_allclose(m[..., 0].sum(1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(m[0, nb], [0.7, 1.5, 0.44, 16.0, 8.0], rtol=1e-12)
    np.testing.assert_allclose(m[0, 12], [0.3, 0.1, 0.3, 0.5, 0.0], rtol=1e-12)
    assert m[1, 0, 0] == 1.0 and not m[1, 1:, 0].any()
    hole = gsd._replace(pft_frac=gsd.pft_frac.at[:, 1].set(jnp.nan))
    h = np.asarray(make_step_land_params_updater(hole, CanopyConfig(), plant_types=True)(*at)[0].plant_types)
    np.testing.assert_array_equal(h[0], m[0])
    assert h[1, 0, 0] == 1.0 and not h[1, 1:, 0].any() and not h[1, :, 1:3].any()
    one = apply_canopy_updater(slice_canopy_updater(
        precompute_canopy_updater(gsd, plant_types=True), np.array([0])), at[0][:1], *at[1:])[0]
    np.testing.assert_array_equal(np.asarray(one.plant_types), m[:1])


def test_optics_cache_is_safe_under_jit():
    """The PFT optics table is cached; filling the cache from inside a jit trace
    must not store a tracer (a second, differently-shaped trace would then fail)."""
    from legoesm.land.canopy import radiative_transfer as _rt
    _rt._clm5_pft_optics_cached.cache_clear()
    f = jax.jit(lambda a, s: canopy_masked_snow_albedo(
        a, s, 1, jnp.full(a.shape, 1.5), jnp.full(a.shape, 0.44),
        jnp.full(a.shape, 16.0), jnp.full(a.shape, 8.0), jnp.full(a.shape, 2.0),
        jnp.full(a.shape, 0.3), jnp.full(a.shape, 0.3),
        jnp.full(a.shape, 0.5)))
    v1 = f(jnp.full(2, 0.12), jnp.full(2, 0.7))
    v2 = f(jnp.full(3, 0.12), jnp.full(3, 0.7))
    np.testing.assert_allclose(np.asarray(v2)[:2], np.asarray(v1), rtol=1e-13)


def test_switch_without_land_params_raises():
    """Two-leaf with no canopy parameters skips the snow layering altogether, so
    the switch would be silently inert: refused."""
    cfg = MultiLayerLandConfig(snow_albedo_feedback=True,
                               surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=False),
                               canopy_snow_masking=True)
    state = init_multilayer_land_state(NCOL, cfg, T_init=265.0)
    with pytest.raises(ValueError, match="canopy_snow_masking"):
        step_multilayer_land_with_diagnostics(
            state, _forcing(), cfg, 1.0, 600.0, lat=jnp.full(NCOL, 1.1))



# Reference values from EXECUTING the verbatim CNVegStructUpdateMod.F90 of CESM 2.1
# (release-clm5.0), burial lines 283-292 (gfortran; scripts/validate/ctsm_burial_oracle.F90
# + ..._cases.txt).  (pft, htop, hbot, snow_depth, tlai, tsai) -> (elai, esai); before them the
# snow [kg/m2] the test puts there (covers from 0.01 to 1); after them what the smooth default
# leaves of leaves + stems above the snow in excess.
BURIAL = [
    (200.0, (2, 16.4, 8.2, 0.30, 1.51, 0.44), (1.5100000000000000E+00, 4.4000000000000000E-01), 0.0),
    (100.0, (2, 16.4, 8.2, 9.00, 1.51, 0.44), (1.3626829268292682E+00, 3.9707317073170728E-01), 0.0),
    (0.6, (11, 0.5, 0.1, 0.30, 0.00, 0.31), (0.0000000000000000E+00, 1.5500000000000000E-01), 0.058198269929244845),
    (3.0, (11, 0.5, 0.1, 0.60, 0.20, 0.31), (0.0000000000000000E+00, 0.0000000000000000E+00), 0.0),
    (50.0, (12, 0.5, 0.0, 0.20, 0.02, 0.30), (0.0000000000000000E+00, 0.0000000000000000E+00), 0.0),
    (0.05, (13, 0.5, 0.0, 0.50, 0.30, 0.40), (0.0000000000000000E+00, 0.0000000000000000E+00), 0.5863640356576589),
    (0.2, (15, 0.1, 0.0, 0.0908, 0.40, 0.10), (2.1840000000000004E-01, 5.4600000000000010E-02), 0.1680422756542096),
    (0.9, (13, 0.5, 0.0, 0.10, 0.30, 0.40), (1.4999999999999999E-01, 2.0000000000000001E-01), 0.015822209317825187),
    (0.15, (1, 0.01, 0.0, 0.30, 0.50, 0.20), (0.0000000000000000E+00, 0.0000000000000000E+00), 0.0),
    (1.0, (0, 0.0, 0.0, 0.30, 0.00, 0.00), (0.0000000000000000E+00, 0.0000000000000000E+00), 0.0),
]


def _above(swe, case, **onset):
    """Leaf and stem area above ``swe`` of snow that lies the case's depth over what it covers."""
    from legoesm.land.multilayer_land import _depth_over_cover
    from legoesm.surface_albedo import LandAlbedoConfig, snow_cover_fraction
    pft, top, bot, deep, lai, sai = case
    cfg = MultiLayerLandConfig(land_albedo=LandAlbedoConfig(snow_depth_crit=15.4, **onset))
    swe = jnp.asarray([float(swe)])
    depth = _depth_over_cover(swe, cfg, deep * snow_cover_fraction(swe, cfg.land_albedo))
    return jnp.stack(rt.clm5_exposed_area(lai, sai, top, bot, pft, depth))[:, 0]


@pytest.mark.parametrize("swe,case,ref,excess", BURIAL)
def test_burial_matches_executed_ctsm_fortran(swe, case, ref, excess):
    np.testing.assert_allclose(_above(swe, case, burial_onset_cover=0.0), ref, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(jnp.sum(_above(swe, case)) - sum(ref), excess, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("pft, top, bot, thick", [(2, 1.5, 0.2, 0.02), (11, 0.5, 0.1, 0.01), (13, 0.5, 0.0, 0.004)])
def test_burial_fades_with_the_last_snow(pft, top, bot, thick):
    """Slopes through the onset agree with finite differences; without snow all stands and the
    slope is finite; the hard form has no slope there but stays finite too."""
    from jax.test_util import check_grads
    from legoesm.land.multilayer_land import _depth_over_cover
    from legoesm.surface_albedo import LandAlbedoConfig
    def leaves(swe, thickness, **onset):
        cfg = MultiLayerLandConfig(land_albedo=LandAlbedoConfig(snow_depth_crit=15.4, **onset))
        return rt.clm5_exposed_area(2.0, 1.0, top, bot, pft, _depth_over_cover(swe, cfg, thickness))[0]
    for swe in (0.5, 0.9, 5.0):                                       # below, in and above the onset
        check_grads(leaves, (swe, thick * max(swe, 1.0)), order=1, eps=1e-6, rtol=1e-5)
        assert abs(jax.grad(leaves, argnums=1)(swe, thick * max(swe, 1.0))) > 0.1
    for onset in ({}, {"burial_onset_cover": 0.0}):
        assert leaves(0.0, 0.0, **onset) == 2.0
        assert np.all(np.isfinite(jax.grad(lambda s, t: leaves(s, t, **onset), argnums=(0, 1))(0.0, 0.0)))


def test_tower_override_refused_even_after_cache_fill(monkeypatch):
    from legoesm.land.canopy import radiative_transfer as _rt
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import MLclm_varctl
    _rt._clm5_pft_optics()                      # fill the cache with defaults
    monkeypatch.setattr(MLclm_varctl, "pftcon_val", 1)
    with pytest.raises(ValueError, match="pftcon_val"):
        _rt._clm5_pft_optics()


def test_finite_and_bounded_over_all_plants_and_light():
    """Sweep every PFT, sun angle, plant area, ground albedo and diffuse share:
    a NaN here would be silently replaced by the land step's held-column
    fallback, so it must never be produced."""
    pft = np.arange(17.0)
    cz = np.array([0.0, 0.02, 0.1, 0.4, 1.0])
    vai = np.array([0.0, 1e-6, 1e-3, 0.06, 0.5, 2.0, 6.0])      # tiny: almost buried
    grd = np.array([0.05, 0.5, 0.95])
    fd = np.array([0.0, 0.5, 1.0])
    depth = np.array([0.0, 0.3, 1.0, 3.0])   # reaches short plants AND hbot = 2 m
    P, C, V, G, F, D = (x.ravel() for x in np.meshgrid(
        pft, cz, vai, grd, fd, depth, indexing="ij"))
    for band in (0, 1):
        out = np.asarray(canopy_masked_snow_albedo(
            np.minimum(G, 0.3), G, band, 0.7 * V, 0.3 * V, np.full_like(V, 10.0),
            np.full_like(V, 2.0), P, D, C, F))
        assert np.all(np.isfinite(out)), band
        assert np.all((out > 0.0) & (out < 1.0)), (out.min(), out.max())


def test_switch_off_ignores_the_new_structure_fields():
    """With the switch off, carrying SAI_dom/hbot_dom/pft_dom or not gives the
    same land step bit for bit (the fields are read only by the masking)."""
    cfg = MultiLayerLandConfig(snow_albedo_feedback=True,
                               surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=False))
    state = init_multilayer_land_state(NCOL, cfg, T_init=265.0)
    state = state._replace(snow_depth=jnp.asarray([0.0, 200.0, 200.0, 5.0]))
    base = bare_canopy_params(NCOL)._replace(
        LAI=jnp.full(NCOL, 1.5), hc=jnp.full(NCOL, 16.0),
        ALB_VIS=jnp.full(NCOL, 0.06), ALB_NIR=jnp.full(NCOL, 0.12))
    full = bare_canopy_params(NCOL, canopy_structure=True)._replace(
        LAI=base.LAI, hc=base.hc, ALB_VIS=base.ALB_VIS, ALB_NIR=base.ALB_NIR,
        SAI_dom=jnp.full(NCOL, 0.44), hbot_dom=jnp.full(NCOL, 8.0),
        pft_dom=jnp.full(NCOL, 2.0))
    outs = [step_multilayer_land_with_diagnostics(
        state, _forcing(), cfg, 1.0, 600.0, lat=jnp.full(NCOL, 1.1), land_params=lp)
        for lp in (base, full)]
    la, lb = jax.tree.leaves(outs[0][:2]), jax.tree.leaves(outs[1][:2])
    assert len(la) == len(lb) > 10
    for x, y in zip(la, lb):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()



def test_burial_uses_physical_snow_cover_not_the_albedo_scale():
    """User 2026-10-03: the calibrated snow_cover_scale is a brightness knob; the
    burial sees the physical cover.  Grass under deep snow with a scale of 0.5:
    physical cover ~1 -> fully buried -> the column is the plain snowy ground."""
    from legoesm.land.multilayer_land import _canopy_masked_band
    from legoesm.surface_albedo import LandAlbedoConfig
    la = LandAlbedoConfig(snow_cover_scale=jnp.full(NCOL, 0.5))
    cfg = MultiLayerLandConfig(snow_albedo_feedback=True, land_albedo=la,
                               surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=False),
                               canopy_snow_masking=True)
    lp = bare_canopy_params(NCOL, canopy_structure=True)._replace(
        LAI=jnp.full(NCOL, 0.3), SAI_dom=jnp.full(NCOL, 0.4), hc=jnp.full(NCOL, 0.5),
        hbot_dom=jnp.zeros(NCOL), pft_dom=jnp.full(NCOL, 13.0))
    swe = jnp.full(NCOL, 300.0)                      # 1.2 m of snow
    snowy = lambda a, band, f_dif: a + 0.6  # noqa: E731
    f = _canopy_masked_band(snowy, lp, None, swe, cfg, 0, _forcing())
    out = np.asarray(f(jnp.full(NCOL, 0.1)))
    np.testing.assert_array_equal(out, np.full(NCOL, 0.7))


def test_masking_uses_clm5_optics_of_the_band():
    """The masked column uses CLM5 pftcon optics of the requested band: NET
    boreal (PFT 2), deep snow, nothing buried -> delta form evaluated with the
    explicit CLM5 visible / near-infrared leaf and stem values."""
    lai, sai = 1.51, 0.44
    for band, (rl, tl, rs, ts) in ((0, (0.07, 0.05, 0.16, 0.001)),
                                   (1, (0.35, 0.10, 0.39, 0.001))):
        got = _masked(0.06, 0.74, band=band, cosz=np.array([0.3]),
                      f_diffuse=np.array([1.0]))
        ts_ = lambda g: float(clm5_two_stream_albedo(
            np.array([lai + sai]), np.array([lai / (lai + sai)]), rl, tl, rs, ts,
            0.01, np.array([0.3]), np.array([g]))[1][0])
        np.testing.assert_allclose(got, 0.06 + (ts_(0.74) - ts_(0.06)), rtol=1e-12)


def test_burial_takes_the_depth_of_the_snow_layers():
    """40 kg/m2 on short grass (CLM5 buries it at 0.2 m): layers at the bulk density bury
    as the bulk pack does, at 400 kg/m3 (0.1 m over the cell, 0.15 m over the two thirds it
    covers) a quarter of the grass stays above the snow, and the step exports a darker cell."""
    from legoesm import constants
    from legoesm.land.multilayer_land import (
        _canopy_exposed_vai, _pack_depth, seed_snow_layers)
    bulk = MultiLayerLandConfig(snow_albedo_feedback=True, surface_scheme=TwoLeafCanopyConfig(),
                                canopy_snow_masking=True)
    cfg = bulk._replace(snow_scheme="layered")
    lp = bare_canopy_params(NCOL, canopy_structure=True)._replace(
        LAI=jnp.full(NCOL, 1.5), SAI_dom=jnp.full(NCOL, 0.5), hc=jnp.full(NCOL, 0.25),
        hbot_dom=jnp.zeros(NCOL), pft_dom=jnp.full(NCOL, 13.0),
        ALB_VIS=jnp.full(NCOL, 0.06), ALB_NIR=jnp.full(NCOL, 0.12))
    swe, albedo = jnp.full(NCOL, 40.0), {}
    state = init_multilayer_land_state(NCOL, cfg, T_init=265.0)._replace(snow_depth=swe)
    for rho in (constants.rho_snow_land, 400.0):
        s = seed_snow_layers(state, cfg._replace(snow_column=cfg.snow_column._replace(seed_density=rho)))
        np.testing.assert_allclose(_pack_depth(s, cfg), 40.0 / rho, rtol=1e-12)
        got = _canopy_exposed_vai(lp, lp.LAI, swe, cfg, depth=_pack_depth(s, cfg))
        if rho == 400.0:
            np.testing.assert_allclose(got, 2.0 * (1.0 - 0.1 / math.tanh(40.0 / 50.0) / 0.2), rtol=1e-12)
        else:
            np.testing.assert_allclose(got, _canopy_exposed_vai(lp, lp.LAI, swe, bulk), rtol=1e-12)
        albedo[rho] = np.asarray(step_multilayer_land_with_diagnostics(
            s, _forcing(), cfg, 1.0, 600.0, lat=jnp.full(NCOL, 1.1), land_params=lp)[1].albedo)
    assert _pack_depth(state, bulk) is None
    assert (albedo[400.0] < albedo[constants.rho_snow_land] - 0.03).all(), albedo


def test_zero_ground_albedo_keeps_gradients_finite():
    """A zero ground albedo (also where no canopy exists) must not put an
    infinite term into the two-stream: the inactive branch would NaN the VJP."""
    def f(ag):
        albd, albi = clm5_two_stream_albedo(
            jnp.array([0.0, 2.0]), jnp.array([0.0, 0.8]), 0.07, 0.05, 0.16,
            0.001, 0.01, jnp.array([0.5, 0.5]), ag)
        return jnp.sum(albd + albi)
    g = jax.grad(f)(jnp.zeros(2))
    assert np.all(np.isfinite(np.asarray(g)))
    assert np.isfinite(float(f(jnp.zeros(2))))


def test_switch_with_elevation_bands_raises():
    from legoesm.land.snow_bands import ElevationSnowBandConfig
    cfg = MultiLayerLandConfig(
        snow_albedo_feedback=True, surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=False),
        canopy_snow_masking=True,
        elev_bands=ElevationSnowBandConfig(band_dz=jnp.zeros((NCOL, 2))))
    state = init_multilayer_land_state(NCOL, cfg._replace(elev_bands=None),
                                       T_init=265.0)
    lp = bare_canopy_params(NCOL, canopy_structure=True)
    with pytest.raises(ValueError, match="no elevation bands"):
        step_multilayer_land_with_diagnostics(
            state, _forcing(), cfg, 1.0, 600.0, lat=jnp.full(NCOL, 1.1),
            land_params=lp)
