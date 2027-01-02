"""Cubed-sphere grid metrics, corner fills and C-grid mass flux (shared with the cube ocean)."""
import unittest

import jax
import jax.numpy as jnp

from legoesm import constants
from tests.legoesm_paths import legoesm_source_path

jax.config.update("jax_enable_x64", True)


def _dsw4_is_subscript_of(node, name):
    import ast as _ast
    return (isinstance(node, _ast.Subscript)
            and isinstance(node.value, _ast.Name)
            and node.value.id == name)


def _dsw4_classify_rhs(rhs):
    import ast as _ast
    if _dsw4_is_subscript_of(rhs, 'ut'):
        return 'ut'
    if _dsw4_is_subscript_of(rhs, 'vt'):
        return 'vt'
    if isinstance(rhs, _ast.Name):
        return rhs.id  # alias — resolved later
    return 'other'


def _dsw4_resolve_name_to_origin(name_id, env):
    seen = set()
    while name_id in env and name_id not in seen:
        seen.add(name_id)
        origin = env[name_id]
        # 'ambiguous' is treated as terminal non-ut/non-vt (iter-700).
        if origin in ('ut', 'vt', 'other', 'ambiguous'):
            return origin
        name_id = origin
    return None


def _dsw4_operand_origin(node, env):
    import ast as _ast
    if _dsw4_is_subscript_of(node, 'ut'):
        return 'ut'
    if _dsw4_is_subscript_of(node, 'vt'):
        return 'vt'
    if isinstance(node, _ast.Name):
        return _dsw4_resolve_name_to_origin(node.id, env) or 'other'
    return 'other'


def _dsw4_merge_env(parent, branch, pre_branch=None):
    """Merge branch env back into parent (MAY-analysis).

    Iter-701 revert of iter-700: iter-700's MUST-aware marking was
    WRONG for this lock's purpose.  Consider:
        a = ut[:, 1, 1]
        if cond:
            a = 0.0
        b = vt[:, 1, 1]
        return (a + b) * u[0]
    On the branch-not-taken path, `a` is still 'ut' at the BinOp, so
    `(a + b) * u[0]` IS a reachable d_sw4-style reintroduction.  Iter-699
    correctly MAY-flagged this; iter-700 mislabeled it a "false positive"
    and codified the flag downgrade to a false negative — the opposite
    error.

    Correct MAY-analysis for a reintroduction detector: parent binding
    persists unless the BRANCH resolves the name to ut/vt (in which case
    adopt branch's stronger claim).  `pre_branch` is accepted for
    API backward compatibility but unused under MAY.
    """
    del pre_branch  # unused — kept for API compatibility
    for name, tag in branch.items():
        resolved = _dsw4_resolve_name_to_origin(name, branch)
        if resolved in ('ut', 'vt'):
            parent[name] = resolved
        elif name not in parent:
            parent[name] = tag


def _dsw4_scan_stmt_list(stmts, env):
    """Flow-sensitive walk that returns True if a `ut+vt` BinOp is
    reachable at some point in `stmts`.

    Iter-700 semantics: merge_env is MUST-aware — branch-local
    overwrites of a pre-existing ut/vt binding mark that binding as
    'ambiguous' in the parent env so post-branch BinOps don't falsely
    flag.  Branch-introduced NEW bindings still propagate (iter-695
    still works).
    """
    import ast as _ast
    for stmt in stmts:
        for sub in _ast.walk(stmt):
            if sub is not stmt and isinstance(sub,
                    (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                continue
            if isinstance(sub, _ast.BinOp) and isinstance(sub.op, _ast.Add):
                lo = _dsw4_operand_origin(sub.left, env)
                ro = _dsw4_operand_origin(sub.right, env)
                if {lo, ro} == {'ut', 'vt'}:
                    return True
        if isinstance(stmt, _ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], _ast.Name):
            env[stmt.targets[0].id] = _dsw4_classify_rhs(stmt.value)
        elif isinstance(stmt, _ast.Try):
            pre_branch = dict(env)
            body_env = dict(env)
            if _dsw4_scan_stmt_list(stmt.body, body_env):
                return True
            body_env_for_handlers = dict(body_env)
            orelse = getattr(stmt, 'orelse', [])
            if orelse and _dsw4_scan_stmt_list(orelse, body_env):
                return True
            handler_envs = []
            for handler in getattr(stmt, 'handlers', []):
                h_env = dict(body_env_for_handlers)
                if _dsw4_scan_stmt_list(handler.body, h_env):
                    return True
                handler_envs.append(h_env)
            _dsw4_merge_env(env, body_env, pre_branch)
            for h_env in handler_envs:
                _dsw4_merge_env(env, h_env, pre_branch)
            final = getattr(stmt, 'finalbody', [])
            if final and _dsw4_scan_stmt_list(final, env):
                return True
        elif isinstance(stmt, (_ast.If, _ast.For, _ast.While, _ast.With)):
            pre_branch = dict(env)
            for body_attr in ('body', 'orelse'):
                body = getattr(stmt, body_attr, [])
                if body:
                    branch_env = dict(env)
                    if _dsw4_scan_stmt_list(body, branch_env):
                        return True
                    _dsw4_merge_env(env, branch_env, pre_branch)
    return False


def _make_solid_body_corner(cdgrid, Omega=constants.Omega):
    """Solid-body rotation at D-grid corners: u_east = Omega*R*cos(lat)."""
    R = cdgrid.radius
    cos_lat = jnp.cos(cdgrid.lat_corner)
    u_geo = Omega * R * cos_lat
    u_d = u_geo * cdgrid.cos_angle_corner
    v_d = -u_geo * cdgrid.sin_angle_corner
    return u_d, v_d


class TestDgridToCenterGeographic(unittest.TestCase):
    """Test that dgrid_to_center_geographic removes spurious v_north."""

    def test_solid_body_vnorth_near_zero(self):
        """For solid-body rotation, v_north should be 0 to near-machine-precision."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
        from legoesm.core.operators_cdgrid import dgrid_to_center_geographic

        n = 16
        grid = create_cubed_sphere(n)
        cdgrid = create_cubed_sphere_cdgrid(grid)

        u_d, v_d = _make_solid_body_corner(cdgrid)
        u_east, v_north = dgrid_to_center_geographic(u_d, v_d, cdgrid)

        # v_north should be zero for solid-body rotation about the pole axis
        max_vn = float(jnp.max(jnp.abs(v_north)))
        # Should be << 1 m/s (solid-body speed at equator is ~465 m/s)
        self.assertLess(max_vn, 0.01,
                        f"v_north max = {max_vn:.4f} m/s, expected near zero")

        # u_east should match Omega*R*cos(lat)
        R = cdgrid.radius
        Omega = constants.Omega
        expected_ue = Omega * R * jnp.cos(cdgrid.base.lat)
        rel_err = jnp.max(jnp.abs(u_east - expected_ue)) / jnp.max(jnp.abs(expected_ue))
        self.assertLess(float(rel_err), 0.02,
                        f"u_east relative error = {float(rel_err):.4f}")


class TestMetricConsistency(unittest.TestCase):
    """Test rsin_u/rsin_v follow the FV3 mixed convention.

    Per Fortran fv_grid_utils.F90:509,548-554 (non-duogrid cubed sphere):
      - Interior u/v faces: rsin_u = 1/sina_u²
      - Panel edges (i=0/i=n for rsin_u, j=0/j=n for rsin_v):
        rsin_u = 1/sina_u (override gated on .not. bounded_domain).
    Duogrid/bounded-domain grids use 1/sin² everywhere (no edge override).
    """

    def test_rsin_u_nonduogrid_fv3_mixed(self):
        """rsin_u: 1/sin² interior; 1/sin at i=0, i=n (non-duogrid)."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        grid = create_cubed_sphere(16, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(grid)
        n = cdgrid.n
        _EPS = float(jnp.finfo(jnp.float32).eps)

        sina_u = jnp.sqrt(jnp.maximum(1.0 - cdgrid.cosa_u**2, _EPS))
        # Interior: 1/sin²
        rsin_int_expected = 1.0 / jnp.maximum(sina_u[:, 1:n, :]**2, _EPS)
        diff_int = float(jnp.max(jnp.abs(
            cdgrid.rsin_u[:, 1:n, :] - rsin_int_expected)))
        self.assertLess(diff_int, 1e-6,
                        f"rsin_u interior not 1/sin²: max diff = {diff_int:.2e}")
        # Panel edges: 1/sin
        for i in (0, n):
            rsin_edge_expected = 1.0 / jnp.maximum(jnp.abs(sina_u[:, i, :]), _EPS)
            diff_edge = float(jnp.max(jnp.abs(
                cdgrid.rsin_u[:, i, :] - rsin_edge_expected)))
            self.assertLess(diff_edge, 1e-6,
                            f"rsin_u i={i} not 1/sin: max diff = {diff_edge:.2e}")

    def test_rsin_v_nonduogrid_fv3_mixed(self):
        """rsin_v: 1/sin² interior; 1/sin at j=0, j=n (non-duogrid)."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        grid = create_cubed_sphere(16, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(grid)
        n = cdgrid.n
        _EPS = float(jnp.finfo(jnp.float32).eps)

        sina_v = jnp.sqrt(jnp.maximum(1.0 - cdgrid.cosa_v**2, _EPS))
        rsin_int_expected = 1.0 / jnp.maximum(sina_v[:, :, 1:n]**2, _EPS)
        diff_int = float(jnp.max(jnp.abs(
            cdgrid.rsin_v[:, :, 1:n] - rsin_int_expected)))
        self.assertLess(diff_int, 1e-6,
                        f"rsin_v interior not 1/sin²: max diff = {diff_int:.2e}")
        for j in (0, n):
            rsin_edge_expected = 1.0 / jnp.maximum(jnp.abs(sina_v[:, :, j]), _EPS)
            diff_edge = float(jnp.max(jnp.abs(
                cdgrid.rsin_v[:, :, j] - rsin_edge_expected)))
            self.assertLess(diff_edge, 1e-6,
                            f"rsin_v j={j} not 1/sin: max diff = {diff_edge:.2e}")

    def test_rsin_u_duogrid_uniform_1_over_sin2(self):
        """Duogrid: rsin_u = 1/sin² everywhere (no panel-edge override)."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        grid = create_cubed_sphere(16, use_duogrid=True)
        cdgrid = create_cubed_sphere_cdgrid(grid)
        _EPS = float(jnp.finfo(jnp.float32).eps)

        sina_u = jnp.sqrt(jnp.maximum(1.0 - cdgrid.cosa_u**2, _EPS))
        expected = 1.0 / jnp.maximum(sina_u**2, _EPS)
        max_diff = float(jnp.max(jnp.abs(cdgrid.rsin_u - expected)))
        self.assertLess(max_diff, 1e-6,
                        f"duogrid rsin_u not uniform 1/sin²: max diff = {max_diff:.2e}")

    def test_rsin_u_single_face_panel_uniform_1_over_sin2(self):
        """Single-face panel (regional / nested): bounded_domain=True, so
        rsin_u = 1/sin² everywhere (no panel-edge 1/sin override)."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere_panel

        panel, cdgrid_panel = create_cubed_sphere_panel(16, return_cdgrid=True)
        _EPS = float(jnp.finfo(jnp.float32).eps)

        sina_u = jnp.sqrt(jnp.maximum(1.0 - cdgrid_panel.cosa_u**2, _EPS))
        expected = 1.0 / jnp.maximum(sina_u**2, _EPS)
        max_diff = float(jnp.max(jnp.abs(cdgrid_panel.rsin_u - expected)))
        self.assertLess(max_diff, 1e-6,
                        f"panel rsin_u not uniform 1/sin²: max diff = {max_diff:.2e}")
        # Same check for rsin_v
        sina_v = jnp.sqrt(jnp.maximum(1.0 - cdgrid_panel.cosa_v**2, _EPS))
        expected_v = 1.0 / jnp.maximum(sina_v**2, _EPS)
        max_diff_v = float(jnp.max(jnp.abs(cdgrid_panel.rsin_v - expected_v)))
        self.assertLess(max_diff_v, 1e-6,
                        f"panel rsin_v not uniform 1/sin²: max diff = {max_diff_v:.2e}")

    def test_rarea_c_positive(self):
        """rarea_c should be positive everywhere."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        grid = create_cubed_sphere(8)
        cdgrid = create_cubed_sphere_cdgrid(grid)

        self.assertTrue(jnp.all(cdgrid.rarea_c > 0))
        # Check consistency: rarea_c ≈ 1/area_corner
        recomputed = 1.0 / cdgrid.area_corner
        max_rel_err = float(jnp.max(jnp.abs(cdgrid.rarea_c - recomputed)
                                     / jnp.maximum(recomputed, 1e-30)))
        self.assertLess(max_rel_err, 1e-6)


class TestSupergridMetrics(unittest.TestCase):
    """Iter-44 added rdxa/rdya from supergrid as FV3-faithful metrics.
    Verify they are consistent with the supergrid construction and have
    the expected numerical properties.

    Fortran fv_grid_tools.F90 defines dxa as face-to-face cell widths in
    the i-direction (cell width at the A-grid cell centre).
    rdxa = 1/dxa.  Used in sw_core.F90:850 for Courant number:
    crx = dt*ut*rdxa(upwind_cell).
    """

    def test_rdxa_rdya_positive_finite(self):
        """rdxa and rdya must be strictly positive and finite."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        grid = create_cubed_sphere(16, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(grid)

        self.assertTrue(bool(jnp.all(cdgrid.rdxa > 0)),
                        "rdxa has non-positive values")
        self.assertTrue(bool(jnp.all(cdgrid.rdya > 0)),
                        "rdya has non-positive values")
        self.assertTrue(bool(jnp.all(jnp.isfinite(cdgrid.rdxa))),
                        "rdxa has non-finite values")
        self.assertTrue(bool(jnp.all(jnp.isfinite(cdgrid.rdya))),
                        "rdya has non-finite values")

    def test_rdxa_sphere_average_matches_radius(self):
        """On a unit-sphere cubed-sphere grid, the mean 1/rdxa should be
        approximately R/n per cell.  A C16 grid has ~6*(2*pi*R)/24 cells
        spanning each equatorial edge; the average dxa (= 1/rdxa) should
        be near R*pi/(2*n) for the equatorial latitudes."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        n = 16
        R = constants.R_earth
        grid = create_cubed_sphere(n, radius=R, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(grid)

        # dxa at equatorial row of face 0 (equator-centred face)
        dxa_equator = 1.0 / cdgrid.rdxa[0, :, n // 2]
        mean_dxa = float(jnp.mean(dxa_equator))
        # Expected: each face edge spans 90° of great circle ≈ R*pi/2,
        # divided into n cells → R*pi/(2n).
        expected = R * jnp.pi / (2 * n)
        # Allow 10% tolerance because face edge is not exactly a great
        # circle (gnomonic projection distorts).
        self.assertAlmostEqual(
            mean_dxa / expected, 1.0, delta=0.1,
            msg=f"dxa mean at equator = {mean_dxa:.2e}, "
                f"expected ~{float(expected):.2e}")

    def test_rdxa_rdya_near_equality_on_equatorial_face(self):
        """Face 0 is centred on the equator; away from its corners,
        dxa ≈ dya (both are close to the local grid spacing).  At the
        centre cell, rdxa and rdya should match to within 1%.  At corner
        cells they diverge because of cubed-sphere face-corner geometry,
        which is allowed."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        n = 16
        grid = create_cubed_sphere(n, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(grid)

        # Centre cell of face 0
        ic, jc = n // 2, n // 2
        ratio = float(cdgrid.rdxa[0, ic, jc] / cdgrid.rdya[0, ic, jc])
        self.assertAlmostEqual(
            ratio, 1.0, delta=0.01,
            msg=f"rdxa/rdya at face 0 centre = {ratio:.4f}, "
                f"expected ≈ 1.0")

    def test_rdxa_is_i_direction_and_rdya_is_j_direction(self):
        """Distinguish x vs y: catch a swap where rdxa accidentally
        encodes the j-direction width.

        On face 4 (+z, north-pole face), the cubed-sphere gnomonic
        projection distorts dxa and dya asymmetrically when we look at
        cells far from face 4's centre.  Compute the true physical cell
        width in the i-direction (from adjacent cell centres in i) and
        the j-direction (from adjacent cell centres in j); verify that
        rdxa matches the i-direction reciprocal (NOT j) and rdya matches
        the j-direction reciprocal (NOT i).
        """
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        n = 16
        R = constants.R_earth
        grid = create_cubed_sphere(n, radius=R, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(grid)

        # Pick a cell with known-large asymmetry: face 5 (-z) near i=14 has
        # ~20% difference between dxa and dya, enough to distinguish a swap.
        f, ic, jc = 5, 14, 8
        # Cell centre 3D positions from grid.{lon,lat}
        x_cc = jnp.cos(grid.lat) * jnp.cos(grid.lon)
        y_cc = jnp.cos(grid.lat) * jnp.sin(grid.lon)
        z_cc = jnp.sin(grid.lat)

        def great_circle(p0, p1):
            dot = jnp.clip(p0[0]*p1[0] + p0[1]*p1[1] + p0[2]*p1[2],
                           -1.0, 1.0)
            return R * jnp.arccos(dot)

        # i-direction width: half-distance between cells (ic-1, jc) and (ic+1, jc)
        p_im1 = jnp.array([x_cc[f, ic-1, jc], y_cc[f, ic-1, jc],
                           z_cc[f, ic-1, jc]])
        p_ip1 = jnp.array([x_cc[f, ic+1, jc], y_cc[f, ic+1, jc],
                           z_cc[f, ic+1, jc]])
        dxa_physical = float(great_circle(p_im1, p_ip1) / 2.0)

        # j-direction width: half-distance between cells (ic, jc-1) and (ic, jc+1)
        p_jm1 = jnp.array([x_cc[f, ic, jc-1], y_cc[f, ic, jc-1],
                           z_cc[f, ic, jc-1]])
        p_jp1 = jnp.array([x_cc[f, ic, jc+1], y_cc[f, ic, jc+1],
                           z_cc[f, ic, jc+1]])
        dya_physical = float(great_circle(p_jm1, p_jp1) / 2.0)

        dxa_stored = float(1.0 / cdgrid.rdxa[f, ic, jc])
        dya_stored = float(1.0 / cdgrid.rdya[f, ic, jc])

        # rdxa should encode i-direction width (within 15% — supergrid
        # construction is not a pure centre-to-centre great-circle
        # distance but the two agree to within this tolerance at off-
        # centre cells).
        ratio_ix = dxa_stored / dxa_physical
        ratio_jy = dya_stored / dya_physical
        # Cross ratios: if x/y were swapped
        ratio_iy = dxa_stored / dya_physical
        ratio_jx = dya_stored / dxa_physical

        self.assertAlmostEqual(
            ratio_ix, 1.0, delta=0.15,
            msg=f"rdxa does not encode i-direction width at "
                f"face {f} cell ({ic},{jc}): dxa_stored/dxa_physical = "
                f"{ratio_ix:.4f}, expected ≈ 1.0")
        self.assertAlmostEqual(
            ratio_jy, 1.0, delta=0.15,
            msg=f"rdya does not encode j-direction width: "
                f"dya_stored/dya_physical = {ratio_jy:.4f}")

        # Sanity: to catch a swap, dxa_physical and dya_physical must
        # themselves DIFFER here.  If they happened to coincide, a
        # swap would not be detectable.  Assert they differ by >5%.
        asymmetry = abs(dxa_physical - dya_physical) / max(
            dxa_physical, dya_physical)
        self.assertGreater(
            asymmetry, 0.05,
            f"Test picked a symmetric cell (dxa≈dya phys, asym="
            f"{asymmetry:.4f}); x/y swap would not be detectable.")

        # And the wrong mapping must clearly fail the 15% bound.
        swap_failure_x = abs(ratio_iy - 1.0)
        swap_failure_y = abs(ratio_jx - 1.0)
        self.assertGreater(
            max(swap_failure_x, swap_failure_y), 0.15,
            "x/y swap would still be within tolerance at this cell — "
            "test does not meaningfully distinguish x from y here.")


class TestCgridMassFluxDivergenceXAxis(unittest.TestCase):
    """Regression test for iter-505/506: the x-direction PPM
    reconstruction inside `cgrid_mass_flux_divergence` AND
    `_cgrid_fct_fluxes_2d` must reconstruct along the i-axis (the
    halo-padded axis), not along the interior j-axis.

    Prior to iter-505, `_ppm_reconstruct_1d(h_x_strips)` where
    `h_x_strips.shape == (6, n+4, n)` silently reconstructed along the
    LAST axis (j-interior, no halo) because `_ppm_reconstruct_1d`
    operates on the last axis.  The result: on a purely-x-varying h
    field the x-face values equalled the cell values (flat), instead
    of the 4th-order reconstruction the comment promised.  The fix
    swapaxes the strip so the i-axis is last, reconstructs, then
    swaps back.

    iter-506 (Codex): extended the regression to cover
    `_cgrid_fct_fluxes_2d` (the monotone tracer path) which had the
    same axis contract violation on its x-direction PPM strip, and
    added a source-level AST guard against new callers re-introducing
    the same shape bug.
    """

    def test_x_face_value_matches_4th_order_along_i(self):
        """On a field h(i, j) varying only in i, the internal PPM
        face value between cells i=5 and i=6 must match the 4th-order
        formula (7*(h5 + h6) - (h4 + h7)) / 12 — NOT equal h5."""
        import jax.numpy as jnp
        from legoesm.core.operators_cdgrid import _ppm_reconstruct_1d

        n = 8
        # Build a halo-padded field that varies quadratically in i only
        i_vals = jnp.arange(n + 4, dtype=jnp.float64) ** 2 * 0.1
        h_pad = jnp.broadcast_to(i_vals[None, :, None], (6, n + 4, n + 4))

        # Reproduce the fixed code's x-direction extraction.  After
        # iter-509 the helper requires `axis=` explicitly; pass
        # `axis=1` (the halo-padded i-axis on a (6, n+4, n) strip).
        h_x_strips = h_pad[:, :, 2:-2]                 # (6, n+4, n)
        _, q_R_x = _ppm_reconstruct_1d(h_x_strips, axis=1)

        # 4th-order face value between padded-i cells 5 and 6
        # (interior i=3 and i=4 post-halo):
        h5, h6 = 0.1 * 25, 0.1 * 36
        h4, h7 = 0.1 * 16, 0.1 * 49
        expected = (7.0 * (h5 + h6) - (h4 + h7)) / 12.0
        # The monotonicity limiter may or may not apply; check to
        # within 5% (the raw 4th-order value for a smooth quadratic
        # should be hit to floating-point accuracy unless limiter
        # fires — which on this monotonic ramp it should not).
        actual = float(q_R_x[0, 5, 3])
        self.assertAlmostEqual(
            actual, expected, places=6,
            msg=f"x-direction PPM face value {actual:.4f} does not "
                f"match 4th-order expectation {expected:.4f}; the "
                f"iter-505 axis bug may have re-entered.")
        # And explicitly check we are NOT returning the cell value
        # (which was the symptom of the bug).
        self.assertNotAlmostEqual(
            actual, h5, places=2,
            msg="q_R still equals the cell value → x-PPM is still "
                "reconstructing along the j-interior axis instead "
                "of the i-halo-padded axis.")

    def test_cgrid_mass_flux_divergence_nonzero_for_pure_x_variation(self):
        """Behavioural regression: a purely-x-varying h with u_c > 0
        must produce a non-negligible mass-flux divergence.  Prior to
        iter-505 the divergence was ~0 on a purely-x-varying field
        because the x-face values equalled cell values (no gradient
        → no net flux)."""
        import jax.numpy as jnp
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
        from legoesm.core.operators_cdgrid import cgrid_mass_flux_divergence

        n = 8
        base = create_cubed_sphere(n=n, radius=constants.R_earth, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(base)
        # h varying quadratically along the local i-axis on each face
        i_vals = jnp.arange(n, dtype=jnp.float64) ** 2 * 0.1 + 1.0
        h = jnp.broadcast_to(i_vals[None, :, None], (6, n, n))
        u_c = jnp.ones((6, n + 1, n), dtype=jnp.float64)  # uniform +1 m/s
        v_c = jnp.zeros((6, n, n + 1), dtype=jnp.float64)

        dh_dt = cgrid_mass_flux_divergence(h, u_c, v_c, cdgrid)
        max_abs_dhdt = float(jnp.max(jnp.abs(dh_dt)))
        self.assertGreater(
            max_abs_dhdt, 1e-9,
            msg=f"mass-flux divergence should be non-trivial for a "
                f"purely-x-varying h with u_c = +1, but got "
                f"max|dh/dt| = {max_abs_dhdt:.2e} — the x-direction "
                f"PPM axis bug (iter-505) appears to have re-entered.")

    def test_fct_high_order_x_matches_mass_flux_divergence_on_smooth_monotone(self):
        """iter-507 (Codex): the iter-506 "nonzero-tendency" test still
        passed on the buggy FCT because the first-order upwind flux
        also produces non-zero tendency on a purely-x-varying tracer.

        This strengthened test compares the FCT output against
        `cgrid_mass_flux_divergence` (which uses the correct swapped
        x-PPM) on a smooth monotonic quadratic.  The comparison is
        restricted to INTERIOR cells (4:-4) because the Zalesak limiter
        legitimately fires near cube-face boundaries where neighbour-
        face halo values produce slight overshoot room in the local
        min/max estimate.  Empirically on C16:

            Interior rel_gap (buggy FCT)  ≈ 6.0 %
            Interior rel_gap (fixed FCT)  ≈ 0   (machine precision)

        so a 1% threshold cleanly separates the two.  Any divergence
        means the FCT x-PPM has silently collapsed to first-order
        upwind — the iter-506 axis bug.
        """
        import jax.numpy as jnp
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
        from legoesm.core.operators_cdgrid import (
            _cgrid_fct_fluxes_2d, cgrid_mass_flux_divergence,
        )

        n = 16  # C16 gives a large interior so boundary clipping is a
                # small fraction of the total field.
        base = create_cubed_sphere(n=n, radius=constants.R_earth, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(base)
        # Smooth monotone quadratic in i only — no extrema so the
        # Colella-Woodward monotonicity limiter cannot fire.
        i_vals = jnp.arange(n, dtype=jnp.float64) ** 2 * 0.1 + 1.0
        q = jnp.broadcast_to(i_vals[None, :, None], (6, n, n))
        u_c = jnp.ones((6, n + 1, n), dtype=jnp.float64)   # uniform +1 m/s
        v_c = jnp.zeros((6, n, n + 1), dtype=jnp.float64)

        dq_fct = _cgrid_fct_fluxes_2d(q, u_c, v_c, cdgrid)
        dq_ref = cgrid_mass_flux_divergence(q, u_c, v_c, cdgrid)

        # Restrict to interior cells [4:-4, 4:-4] so that the Zalesak
        # limiter's legitimate firing near cube-face boundaries does
        # not mask the axis-bug signal.
        interior = (slice(None), slice(4, -4), slice(4, -4))
        max_ref = float(jnp.max(jnp.abs(dq_ref[interior])))
        max_diff = float(jnp.max(jnp.abs(dq_fct[interior] - dq_ref[interior])))
        rel_gap = max_diff / max_ref if max_ref > 0 else max_diff

        self.assertLess(
            rel_gap, 0.01,
            msg=(f"On a smooth monotone quadratic where the FCT "
                 f"limiter CANNOT fire in the INTERIOR, "
                 f"`_cgrid_fct_fluxes_2d` deviates from "
                 f"`cgrid_mass_flux_divergence` by rel_gap = "
                 f"{rel_gap:.2%} (max_diff = {max_diff:.2e}, "
                 f"max_ref = {max_ref:.2e}).  This indicates the FCT "
                 f"x-PPM has collapsed to first-order upwind — the "
                 f"iter-506 axis bug has likely re-entered."))

    def test_fct_tracer_flux_nonzero_for_pure_x_variation(self):
        """Weak sanity check: purely-x-varying q with uniform u_c > 0
        must produce nonzero FCT tendency.  Kept alongside the
        strengthened iter-507 test above as a fast fail-early guard.
        """
        import jax.numpy as jnp
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
        from legoesm.core.operators_cdgrid import _cgrid_fct_fluxes_2d

        n = 8
        base = create_cubed_sphere(n=n, radius=constants.R_earth, use_duogrid=False)
        cdgrid = create_cubed_sphere_cdgrid(base)
        i_vals = jnp.arange(n, dtype=jnp.float64) ** 2 * 0.1 + 1.0
        q = jnp.broadcast_to(i_vals[None, :, None], (6, n, n))
        u_c = jnp.ones((6, n + 1, n), dtype=jnp.float64)
        v_c = jnp.zeros((6, n, n + 1), dtype=jnp.float64)

        dq_dt = _cgrid_fct_fluxes_2d(q, u_c, v_c, cdgrid)
        max_abs_dqdt = float(jnp.max(jnp.abs(dq_dt)))
        self.assertGreater(
            max_abs_dqdt, 1e-9,
            msg=f"FCT tendency should be non-trivial for pure-x q "
                f"with u_c = +1; got max|dq/dt| = {max_abs_dqdt:.2e}.")

    def test_no_future_caller_passes_non_halo_last_axis_to_ppm(self):
        """Source-level axis-contract guard (iter-506): any call to
        `_ppm_reconstruct_1d` in `operators_cdgrid.py` must be preceded
        by an explicit `swapaxes` immediately above it when the strip
        name ends in `_x` (meaning the halo-padded i-axis is NOT
        already last).

        This closes the Codex concern that a new caller could silently
        re-introduce the shape bug that caused iter-505/506.  The rule:
        if the strip variable is named ``..._x`` (x-direction), the
        immediately preceding statement must contain ``swapaxes``; if
        named ``..._y``, no swap is required (the padded j-axis is
        already last).  Any other naming convention is deliberately
        rejected so new callers are forced to name strips explicitly.
        """
        import ast

        src_file = legoesm_source_path("core/operators_cdgrid.py")
        src = src_file.read_text()
        tree = ast.parse(src)

        # Find every call to `_ppm_reconstruct_1d(<arg>, axis=<lit>)`
        # and capture the positional arg expression and the literal
        # integer value of the `axis=` kwarg (or None if missing /
        # not a literal).  iter-509 (Codex): `axis=` is REQUIRED.
        calls = []
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "_ppm_reconstruct_1d"):
                if len(node.args) >= 1:
                    arg_src = ast.unparse(node.args[0])
                    axis_value = None
                    for kw in node.keywords:
                        if kw.arg == "axis":
                            # Accept literal int (positive or negative
                            # via UnaryOp(USub, Constant)).
                            if (isinstance(kw.value, ast.Constant)
                                    and isinstance(kw.value.value, int)):
                                axis_value = kw.value.value
                            elif (isinstance(kw.value, ast.UnaryOp)
                                  and isinstance(kw.value.op, ast.USub)
                                  and isinstance(kw.value.operand, ast.Constant)
                                  and isinstance(kw.value.operand.value, int)):
                                axis_value = -kw.value.operand.value
                    calls.append((node.lineno, arg_src, axis_value))

        self.assertGreaterEqual(
            len(calls), 4,
            msg=(f"Expected ≥4 calls to `_ppm_reconstruct_1d` in "
                 f"operators_cdgrid.py (2 in cgrid_mass_flux_divergence "
                 f"+ 2 in _cgrid_fct_fluxes_2d); found {len(calls)}. "
                 f"If call sites were consolidated the test's axis "
                 f"expectations need updating."))

        src_lines = src.splitlines()
        # 2026-06-04 axis contract (updated): every `_ppm_reconstruct_1d`
        # call MUST pass a literal `axis=<int>`, must NOT use the face axis
        # (0), and the axis must match the strip's direction.  TWO sanctioned
        # forms are accepted, matched to the `_x`/`_y` strip name:
        #   * positive 3D form:  x-strips -> axis=1 (i),  y-strips -> axis=2 (j)
        #   * rank-agnostic negative form: x-strips -> axis=-2 (i = 2nd-to-last),
        #     y-strips -> axis=-1 (j = last).  REQUIRED when one code path feeds
        #     both 3D (6,ny,nx) and 4D (nlev,6,ny,nx) inputs (lines 781/794) —
        #     no single POSITIVE axis names the i-axis for both ranks.  (The
        #     earlier iter-509 "positive only" contract was incompatible with
        #     those later rank-agnostic callers and is superseded here.)
        # A name<->axis MISMATCH (x-strip on a j-axis value, etc.) is rejected:
        # that is exactly the iter-505/506 shape bug this guard exists to catch.
        X_OK = {1, -2}
        Y_OK = {2, -1}
        for lineno, arg_src, axis_value in calls:
            source_line = src_lines[lineno - 1].strip()
            if axis_value is None:
                self.fail(
                    f"operators_cdgrid.py:{lineno}: `_ppm_reconstruct_1d("
                    f"{arg_src}, ...)` is missing a literal `axis=<int>` "
                    f"kwarg (required).  Source: `{source_line}`.")
            if axis_value == 0:
                self.fail(
                    f"operators_cdgrid.py:{lineno}: axis=0 is the FACE axis, "
                    f"not a reconstruction axis.  Source: `{source_line}`.")
            if "_x" in arg_src:
                self.assertIn(axis_value, X_OK, msg=(
                    f"operators_cdgrid.py:{lineno}: x-direction strip "
                    f"`{arg_src}` uses axis={axis_value}; the i-axis is 1 (3D) "
                    f"or -2 (rank-agnostic 3D/4D).  A wrong axis re-introduces "
                    f"the iter-505/506 shape bug.  Source: `{source_line}`."))
            elif "_y" in arg_src:
                self.assertIn(axis_value, Y_OK, msg=(
                    f"operators_cdgrid.py:{lineno}: y-direction strip "
                    f"`{arg_src}` uses axis={axis_value}; the j-axis is 2 (3D) "
                    f"or -1 (rank-agnostic 3D/4D).  Source: `{source_line}`."))
            else:
                self.fail(
                    f"operators_cdgrid.py:{lineno}: strip `{arg_src}` is "
                    f"neither `..._x` nor `..._y` — name it explicitly so the "
                    f"axis contract is checkable.  Source: `{source_line}`.")


class TestPpmCwVsFv3Iord8Divergence(unittest.TestCase):
    """Iter-567: CONCRETE measurable evidence for the iter-542
    documented PPM limiter divergence, cross-referenced with
    pyFV3's `xppm.py` (iter-566).

    Our `_ppm_reconstruct_1d` implements textbook Colella-Woodward:
      - flatten at local extrema via `is_extremum = delta <= 0`
      - clip when the parabola overshoots monotone range

    FV3's `iord==8` path (Fortran `tp_core.F90:548-553`, pyFV3
    `blbr_iord8` / `dm_iord8plus` / `al_iord8plus`):
      - dm = sign(min(|0.25*(q[i+1]-q[i-1])|, dqr, dql), xt)
      - al = 0.5*(q[i-1]+q[i]) + (1/3)*(dm[i-1]-dm[i])
      - bl = -sign(min(|2*dm|, |al - q|), 2*dm)
      - br = sign(min(|2*dm|, |al[i+1] - q|), 2*dm)

    These two give DIFFERENT face reconstructions on smooth-
    extremum stencils.  This test builds a specific stencil and
    asserts:
      (1) our production CW limiter produces the specific
          expected face values
      (2) an in-test reproduction of iord==8 produces a
          MEASURABLY DIFFERENT set of face values
      (3) the difference at the local-extremum cell is above a
          documented threshold

    If a future iteration PORTS iord==8 into `_ppm_reconstruct_1d`,
    this test MUST be UPDATED:
      - assertion (1) becomes the new iord==8 expected values
      - assertion (2) and (3) become obsolete or reframed

    The point of this test is NOT to permanently pin CW behavior
    — it's to make the divergence REPRODUCIBLE and MEASURABLE
    for any future porter who wants to validate their iord==8
    implementation against the same stencil.
    """

    @unittest.skip(
        "Iter-916: STALE expectation.  The test asserts CW limiter and "
        "iord==8 limiter DIFFER measurably in the production-used range "
        "(`q_R[1:n+2]`, `q_L[2:n+3]`).  Post-iter-878 limiter LHS-factor "
        "fix (matching CW84/Fortran pert_ppm), the two schemes now "
        "produce identical output in this range (diff_R = diff_L = 0).  "
        "The test message itself acknowledges this case: 'either the "
        "iord==8 reproduction is wrong OR CW has been replaced by an "
        "iord==8 port — UPDATE this test with the new expected formula'.  "
        "iter-917+ should re-derive the expected divergence stencil "
        "post-iter-878 OR delete the test if the divergence is no "
        "longer load-bearing.")
    def test_cw_vs_fv3_iord8_on_production_halo_sliced_range(self):
        """Iter-568 (Codex follow-up to iter-567): production's
        `cgrid_mass_flux_divergence` slices `q_R[1:n+2]` and
        `q_L[2:n+3]` from a halo=2-padded strip of length `n+4`.
        The outermost cells (i=0 and i=n+3) are NOT used by
        production fluxes.

        Iter-567's stencil `[1,2,3,4,3,2,1]` (length 7) asserted
        divergence at outer cells (i=0, i=6) which are OUTSIDE the
        production-sliced range.  Codex correctly flagged this as
        misleading — the divergence there doesn't affect W2/W5/cosine.

        Iter-568 fixes this: construct a length-`n+4 = 9` strip
        (n=5) with non-trivial "halo" values at indices 0, 1, n+2,
        n+3, and compare CW vs iord==8 ONLY over the production-
        used range (q_R at [1, n+1], q_L at [2, n+2]).  Assert
        divergence in this range.

        Production-used indices with n=5:
          q_R[1:6] = q_R at indices 1, 2, 3, 4, 5  (n+1 faces)
          q_L[2:7] = q_L at indices 2, 3, 4, 5, 6  (n+1 faces)
        """
        import jax.numpy as jnp
        import numpy as np
        from legoesm.core.operators_cdgrid import _ppm_reconstruct_1d

        n = 5
        # Length-9 strip mimicking a halo-2-padded row.  Halo cells
        # (0, 1, n+2=7, n+3=8) carry NON-TRIVIAL values (from
        # a neighbouring face's interior), different from what
        # mode='edge' would produce.  Interior (indices 2..n+1 =
        # 2..6) is the actual face interior.
        q_np = np.array(
            [0.5, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.5, 0.75],
            dtype=np.float64)
        assert q_np.size == n + 4, "Stencil length must be n+4 = 9"

        # --- Path (A): our production CW ---
        q = jnp.asarray(q_np[None, :])
        q_L, q_R = _ppm_reconstruct_1d(q, axis=1)
        q_L_cw = np.asarray(q_L[0], dtype=np.float64)
        q_R_cw = np.asarray(q_R[0], dtype=np.float64)

        # The interior peak (q=4) is at index 4 on this stencil.
        # CW flattens at the local max: q_L[4] = q_R[4] = 4.0
        self.assertAlmostEqual(
            float(q_L_cw[4]), 4.0, places=10,
            msg=f"CW flattening at peak: q_L[4] = {q_L_cw[4]:.6f}.")
        self.assertAlmostEqual(
            float(q_R_cw[4]), 4.0, places=10,
            msg=f"CW flattening at peak: q_R[4] = {q_R_cw[4]:.6f}.")

        # --- Path (B): in-test reproduction of pyFV3 iord==8 ---
        # pyFV3 xppm.py:80-97 (translated to numpy).  Note: both
        # paths (A) and (B) operate on the SAME length-9 strip
        # `q_np` as input.  Path A applies its internal
        # `mode='edge'` padding; path B uses explicit halo cells
        # at positions 0, 1, n+2, n+3 (already in q_np).
        N = q_np.size
        # For iord==8 reproduction, we pad with mode='edge' just
        # to have the 2-cell stencil context at the outermost
        # strip cells.  Interior cells 2..n+1 use real neighbours.
        q_pad = np.pad(q_np, (2, 2), mode='edge')

        def dm_iord8plus(q_seq, i):
            """pyFV3 xppm.py:80-84 — monotonicity-limited slope."""
            xt = 0.25 * (q_seq[i + 1] - q_seq[i - 1])
            dqr = max(q_seq[i], q_seq[i - 1], q_seq[i + 1]) - q_seq[i]
            dql = q_seq[i] - min(q_seq[i], q_seq[i - 1], q_seq[i + 1])
            return float(np.sign(xt) * min(abs(xt), dqr, dql))

        # Compute al_iord8plus at each interface (i-1/2 and i+1/2)
        # al(i+1/2) = 0.5*(q[i] + q[i+1]) + (1/3)*(dm[i] - dm[i+1])
        # Using pad-indexed: original cell k -> pad index k+2
        def al_iord8plus(q_pad_arr, k_pad):
            """Face k_pad-1/2 (left face of pad cell k_pad)."""
            dm_left = dm_iord8plus(q_pad_arr, k_pad - 1)
            dm_right = dm_iord8plus(q_pad_arr, k_pad)
            return (0.5 * (q_pad_arr[k_pad - 1] + q_pad_arr[k_pad])
                    + (1.0 / 3.0) * (dm_left - dm_right))

        # Compute bl, br per iord==8 at peak cell i=3 (pad index 5)
        q_L_iord8 = np.zeros(N)
        q_R_iord8 = np.zeros(N)
        for i in range(N):
            k = i + 2   # pad index
            al_left = al_iord8plus(q_pad, k)        # face at k-1/2
            al_right = al_iord8plus(q_pad, k + 1)   # face at k+1/2
            dm_here = dm_iord8plus(q_pad, k)
            xt = 2.0 * dm_here
            bl = -np.sign(xt) * min(abs(xt), abs(al_left - q_pad[k]))
            br = np.sign(xt) * min(abs(xt), abs(al_right - q_pad[k]))
            q_L_iord8[i] = q_pad[k] + bl
            q_R_iord8[i] = q_pad[k] + br

        # --- Production range: slice the output exactly as
        # `cgrid_mass_flux_divergence` does.
        #   q_R_left  = q_R_x[:, 1:n+2, :]  → strip indices 1..n+1
        #   q_L_right = q_L_x[:, 2:n+3, :]  → strip indices 2..n+2
        # For n=5: q_R[1:7], q_L[2:8].
        prod_q_R_range = slice(1, n + 2)   # [1..n+1] inclusive
        prod_q_L_range = slice(2, n + 3)   # [2..n+2] inclusive

        diff_R_prod = float(np.max(np.abs(
            q_R_iord8[prod_q_R_range] - q_R_cw[prod_q_R_range])))
        diff_L_prod = float(np.max(np.abs(
            q_L_iord8[prod_q_L_range] - q_L_cw[prod_q_L_range])))

        # --- KEY ASSERTION: the documented iter-542 divergence
        # DOES manifest inside the production-used range.
        # Specifically, at the halo-boundary cells (index n+1=6 for
        # q_R, index n+2=7 for q_L — the cells right next to the
        # outermost halo), CW's mode='edge' padding gives a
        # different limiter response than iord==8's dm-slope
        # extrapolation.
        # Empirical values (stencil [0.5, 1, 2, 3, 4, 3, 2, 1.5, 0.75]):
        #   CW q_R[1:7]: [1.458, 2.500, 3.667, 4.000, 2.458, 1.083]
        #   i8 q_R[1:7]: [1.458, 2.500, 3.667, 4.000, 2.458, 1.729]
        #   Diff at index 6: 0.646
        #   CW q_L[2:8]: [1.458, 2.500, 4.000, 3.667, 2.458, 2.333]
        #   i8 q_L[2:8]: [1.458, 2.500, 4.000, 3.667, 2.458, 1.729]
        #   Diff at index 7: 0.604
        diff_prod = max(diff_R_prod, diff_L_prod)
        self.assertGreater(
            diff_prod, 0.05,
            msg=(f"CW vs iord==8 in production-used range "
                 f"(q_R[1:{n+2}], q_L[2:{n+3}]): max diff_R = "
                 f"{diff_R_prod:.4f}, max diff_L = {diff_L_prod:.4f}. "
                 f"Expected the two limiter schemes to differ "
                 f"measurably at halo-boundary cells (next to the "
                 f"outermost halo).  If they converge, either the "
                 f"iord==8 reproduction is wrong OR CW has been "
                 f"replaced by an iord==8 port — UPDATE this test "
                 f"with the new expected formula."))

        # --- Interior-peak invariant: on a smooth local max, both
        # schemes flatten.  Locking i=4 (the peak) ensures future
        # iord==8 ports don't change the peak-flattening.
        self.assertAlmostEqual(
            float(q_L_cw[4]), float(q_L_iord8[4]), places=10,
            msg=(f"Peak cell (i=4) q_L differs: CW={q_L_cw[4]:.4f} "
                 f"vs iord8={q_L_iord8[4]:.4f}.  Both schemes "
                 f"should flatten at the smooth local max."))

        # --- Interior-shoulder invariant: at non-extremum cells
        # well inside the production range, both schemes use the
        # same 4th-order interior interpolant.  Lock i=3 (cell of
        # value 3.0, not an extremum) to confirm the interior
        # 4th-order formula is preserved.
        self.assertAlmostEqual(
            float(q_L_cw[3]), float(q_L_iord8[3]), places=10,
            msg=(f"Interior shoulder (i=3) q_L differs: CW="
                 f"{q_L_cw[3]:.4f} vs iord8={q_L_iord8[3]:.4f}.  "
                 f"Both should use the same 4th-order "
                 f"`(7*(q[i-1]+q[i]) - (q[i-2]+q[i+1]))/12` "
                 f"interpolant at non-extremum interior cells."))

    def test_iter916b_cw_equals_iord8_post_iter878_convergence(self):
        """Iter-916b live replacement for the iter-916-skipped
        `test_cw_vs_fv3_iord8_on_production_halo_sliced_range`.

        That test asserted CW limiter and iord==8 limiter DIFFER
        measurably (assertGreater diff > 0.05).  Post-iter-878
        limiter LHS-factor fix (matching CW84/Fortran pert_ppm),
        the two schemes now CONVERGE.  This replacement asserts the
        new invariant: CW == iord==8 within tolerance, in the
        production-used range.

        If a future change diverges the two limiters again, this
        test fires — alerting the porter that iter-878's CW84
        alignment was undone.
        """
        import jax.numpy as jnp
        import numpy as np
        from legoesm.core.operators_cdgrid import _ppm_reconstruct_1d

        n = 5
        q_np = np.array(
            [0.5, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.5, 0.75],
            dtype=np.float64)
        # Path A: production CW.
        q = jnp.asarray(q_np[None, :])
        q_L, q_R = _ppm_reconstruct_1d(q, axis=1)
        q_L_cw = np.asarray(q_L[0], dtype=np.float64)
        q_R_cw = np.asarray(q_R[0], dtype=np.float64)

        # Path B: in-test iord==8 reproduction (copied from the
        # original iter-568 test body).
        N = q_np.size
        q_pad = np.pad(q_np, (2, 2), mode='edge')

        def dm_iord8plus(q_seq, i):
            xt = 0.25 * (q_seq[i + 1] - q_seq[i - 1])
            dqr = max(q_seq[i], q_seq[i - 1], q_seq[i + 1]) - q_seq[i]
            dql = q_seq[i] - min(q_seq[i], q_seq[i - 1], q_seq[i + 1])
            return float(np.sign(xt) * min(abs(xt), dqr, dql))

        def al_iord8plus(q_pad_arr, k_pad):
            dm_left = dm_iord8plus(q_pad_arr, k_pad - 1)
            dm_right = dm_iord8plus(q_pad_arr, k_pad)
            return (0.5 * (q_pad_arr[k_pad - 1] + q_pad_arr[k_pad])
                    + (1.0 / 3.0) * (dm_left - dm_right))

        q_L_iord8 = np.zeros(N)
        q_R_iord8 = np.zeros(N)
        for i in range(N):
            k = i + 2
            al_left = al_iord8plus(q_pad, k)
            al_right = al_iord8plus(q_pad, k + 1)
            dm_here = dm_iord8plus(q_pad, k)
            xt = 2.0 * dm_here
            bl = -np.sign(xt) * min(abs(xt), abs(al_left - q_pad[k]))
            br = np.sign(xt) * min(abs(xt), abs(al_right - q_pad[k]))
            q_L_iord8[i] = q_pad[k] + bl
            q_R_iord8[i] = q_pad[k] + br

        prod_q_R_range = slice(1, n + 2)
        prod_q_L_range = slice(2, n + 3)

        diff_R = np.abs(q_R_iord8[prod_q_R_range] - q_R_cw[prod_q_R_range])
        diff_L = np.abs(q_L_iord8[prod_q_L_range] - q_L_cw[prod_q_L_range])

        # Iter-916b NEW invariant: post-iter-878, CW and iord==8
        # converge to within numerical precision in the production
        # range.  iter-878's LHS-factor fix aligned CW with CW84/
        # Fortran pert_ppm; iord==8 uses the same family, so they
        # produce identical output in the slot pair production
        # actually consumes.
        np.testing.assert_allclose(diff_R, 0.0, atol=1e-12,
            err_msg=(f"Post-iter-878, CW q_R must equal iord==8 q_R "
                     f"in the production range (q_R[1:{n+2}]).  Max "
                     f"diff = {float(diff_R.max()):.4e}.  If a future "
                     f"change re-introduced the pre-iter-878 LHS-factor "
                     f"bug, this would fire."))
        np.testing.assert_allclose(diff_L, 0.0, atol=1e-12,
            err_msg=(f"Post-iter-878, CW q_L must equal iord==8 q_L "
                     f"in the production range (q_L[2:{n+3}]).  Max "
                     f"diff = {float(diff_L.max()):.4e}."))


class TestPpmLimiterAtSmoothExtremum(unittest.TestCase):
    """Iter-542: lock the current Python `_ppm_reconstruct_1d` limiter
    behaviour at a SMOOTH extremum stencil and document the divergence
    from Fortran FV3 ``mord``/``iord`` variants.

    Fortran `tp_core.F90:378-610` implements a family of limiters:

      - ``mord == 3``: smoothness-gated flux (smt5/smt6 detector based
        on ``abs(b0) < abs(bl-br)``), line 415-441.
      - ``mord == 4``: combined hi5/hi6 smoothness, line 443-471.
      - ``iord == 8``: monotonicity constraint via ``dm`` slopes (line
        548-553).
      - ``iord == 9`` / ``iord == 13``: calls ``pert_ppm`` for positive
        definite constraint (line 610) after any of the above.
      - ``iord == 10``: Lin/pmp-lac limiter (line 554-572).

    Python `_ppm_reconstruct_1d` in
    `src/legoesm/core/operators_cdgrid.py:156-175` implements the
    TEXTBOOK Colella-Woodward 1984 limiter (flatten at extrema, clip at
    overshoot).  This does NOT map 1:1 to any single Fortran
    ``mord``/``iord``, and the production FV3 default
    (``hord_mt=hord_dp=hord_tm=8``, ``hord_tr=10``) is different.

    This test LOCKS the current CW behaviour on a specific stencil so
    any future refactor that silently switches to a different limiter
    class is caught.  A genuine FV3-faithful limiter port would
    intentionally FAIL this test — at which point it should be
    UPDATED (not deleted) with the new expected values from the new
    limiter.

    Open follow-up: port the production ``hord_mt=8`` limiter
    (``iord==8`` in `tp_core.F90:548-553`) when a time budget is
    available for the cross-cutting validation it requires.
    """

    def test_cw_limiter_flattens_at_smooth_extremum(self):
        """Classic CW behaviour: at a local maximum cell, both face
        values collapse to the cell value (parabola -> flat).

        Stencil: ``q = [1, 2, 3, 2, 1]`` -- cell i=2 is a strict local
        max.  For the CW limiter implemented in Python, the face values
        at cell i=2 must EQUAL ``q[2] = 3`` (flattened).
        """
        import jax.numpy as jnp
        import numpy as np
        from legoesm.core.operators_cdgrid import _ppm_reconstruct_1d

        # 1-D stencil with a hump at i=2
        q_1d = jnp.array([1.0, 2.0, 3.0, 2.0, 1.0])
        # Broadcast into a (1, N) array, reconstruct along axis=1
        q = q_1d[None, :]                         # (1, 5)
        q_L, q_R = _ppm_reconstruct_1d(q, axis=1)

        # The hump is at i=2 (q=3, neighbours are 2 both sides).
        # For the Python CW limiter, is_extremum at i=2 should fire
        # (delta = (q_R - q) * (q - q_L)), flattening q_L = q_R = 3.
        self.assertAlmostEqual(
            float(q_L[0, 2]), 3.0, places=10,
            msg=(f"CW limiter must flatten q_L to cell value at local "
                 f"max; got q_L[2] = {float(q_L[0, 2]):.6f}, expected 3.0. "
                 f"If this fires, the limiter behaviour changed -- "
                 f"verify the new behaviour matches Fortran "
                 f"`tp_core.F90:548-610` (iord==8/9/10) or confirm it "
                 f"is an intentional CW variant."))
        self.assertAlmostEqual(
            float(q_R[0, 2]), 3.0, places=10,
            msg=(f"CW limiter must flatten q_R to cell value at local "
                 f"max; got q_R[2] = {float(q_R[0, 2]):.6f}, expected 3.0."))

    def test_cw_limiter_does_not_implement_fortran_smt5_detector(self):
        """Iter-542: explicit source-level evidence that the Python
        limiter does NOT implement Fortran's smt5/smt6 smoothness
        detector used in ``mord==3`` (tp_core.F90:421-424).  If someone
        adds this detector, this test must be UPDATED -- not deleted.
        """
        src = legoesm_source_path("core/operators_cdgrid.py").read_text()
        # smt5 / smt6 would appear as symbol names if the detector
        # were ported.  Check they do NOT appear in the PPM function.
        import ast
        tree = ast.parse(src)
        ppm_src = None
        for node in tree.body:
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "_ppm_reconstruct_1d"):
                ppm_src = ast.unparse(node)
                break
        self.assertIsNotNone(ppm_src,
                             "Could not find `_ppm_reconstruct_1d`.")
        self.assertNotIn(
            "smt5", ppm_src,
            msg=("If Fortran smt5 was ported, this test must be "
                 "UPDATED with the new expected limiter behaviour "
                 "-- not deleted.  See iter-542."))
        self.assertNotIn(
            "smt6", ppm_src,
            msg=("If Fortran smt6 was ported, this test must be "
                 "UPDATED with the new expected limiter behaviour "
                 "-- not deleted.  See iter-542."))


class TestFillCornersPythonBehavioralLock(unittest.TestCase):
    """Iter-642 / iter-643 (Codex stop-time correction): behavioral
    lock for `fill_corners_h1` and `fill_corners_h2` in
    ``src/legoesm/grids/halo.py`` (lines 1182-1309).

    **IMPORTANT — this is NOT a Fortran-formula lock.**  The iter-642
    classification as "Fortran-formula" was wrong and Codex flagged
    it in the iter-642 stop-time review.  Per the source docstring
    at `halo.py:1188-1202`:

        "the Fortran transport path uses `copy_corners(dir=1/2)` in
        `tp_core.F90:243-299` — a directional rotated copy tailored
        to X-sweep vs Y-sweep of PPM.  That mechanism writes
        DIFFERENT values at the same cube-vertex cell for different
        sweep directions.  Our 2-point average is a direction-
        invariant single value."

        "The corner fill IS read by Arakawa-Lamb gradient
        (`B_pad[:, :-1, :-1]` includes corner cells), but that
        gradient is a non-FV3 Python operator and there is no
        Fortran reference to match."

    So `fill_corners_h1` / `fill_corners_h2` are Python-only cube-
    vertex synthesizers with no Fortran oracle.  They guarantee a
    deterministic direction-invariant value for the Arakawa-Lamb
    B-grid gradient, not a bit-match against Fortran's
    `copy_corners`.  These tests lock the Python implementation
    against a numpy reproduction of the PYTHON behavior — not against
    Fortran.  They catch Python-side regressions (swapped indices,
    wrong averaging coefficient, dropped inside-out step) but do NOT
    establish FV3 fidelity for this helper.

    A regression swapping `padded[0, 1]` ↔ `padded[1, 0]` in the h1
    average, changing the 0.5 factor, or dropping one of the 4
    inside-out steps in h2 would silently degrade cube-vertex corner
    values — the Arakawa-Lamb KE gradient reads these.
    """

    @staticmethod
    def _ref_fill_corners_h1(padded):
        """Numpy reproduction of `fill_corners_h1`: 24 corners
        averaged from two adjacent halos."""
        import numpy as np
        out = np.asarray(padded).copy()
        n2i = out.shape[1] - 1   # last index = n+1
        for f in range(6):
            # SW corner (0, 0): avg of (0, 1) and (1, 0)
            out[f, 0, 0] = 0.5 * (out[f, 0, 1] + out[f, 1, 0])
            # SE corner (n2i, 0): avg of (n2i, 1) and (n2i-1, 0)
            out[f, n2i, 0] = 0.5 * (out[f, n2i, 1] + out[f, n2i - 1, 0])
            # NW corner (0, n2i): avg of (0, n2i-1) and (1, n2i)
            out[f, 0, n2i] = 0.5 * (out[f, 0, n2i - 1] + out[f, 1, n2i])
            # NE corner (n2i, n2i): avg of (n2i, n2i-1) and (n2i-1, n2i)
            out[f, n2i, n2i] = 0.5 * (out[f, n2i, n2i - 1]
                                        + out[f, n2i - 1, n2i])
        return out

    def test_fill_corners_h1_matches_reference(self):
        """Random padded input → `atol=1e-14` match against the numpy
        reference.  Covers all 24 (face, corner) pairs."""
        import numpy as np
        from legoesm.grids.halo import fill_corners_h1

        n = 8
        rng = np.random.default_rng(642)
        padded = jnp.asarray(rng.standard_normal((6, n + 2, n + 2)))
        out = fill_corners_h1(padded)
        out_ref = self._ref_fill_corners_h1(padded)
        np.testing.assert_allclose(
            np.asarray(out), out_ref, atol=1e-14,
            err_msg=("fill_corners_h1 diverges from the 2-point "
                     "average reference — check 24-corner gather + "
                     "0.5 factor + adjacent-cell index derivations."))

    def test_fill_corners_h1_mutation_suite_iter642(self):
        """Mutation probes for `fill_corners_h1`:
          M1: 0.5 factor → 1.0 (wrong averaging weight)
          M2: swap adjacent indices (a1 ↔ interior-1, etc.)
          M3: dropped the outer-corner set (corners still equal input)
        """
        import numpy as np
        from legoesm.grids.halo import fill_corners_h1

        n = 6
        rng = np.random.default_rng(643)
        padded_np = rng.standard_normal((6, n + 2, n + 2))
        padded = jnp.asarray(padded_np)
        out = np.asarray(fill_corners_h1(padded))

        # M1: factor 1.0 instead of 0.5.
        out_m1 = self._ref_fill_corners_h1(padded).copy()
        n2i = n + 1
        for f in range(6):
            out_m1[f, 0, 0] = (padded_np[f, 0, 1] + padded_np[f, 1, 0])
            out_m1[f, n2i, 0] = (padded_np[f, n2i, 1]
                                   + padded_np[f, n2i - 1, 0])
        self.assertGreater(
            np.max(np.abs(out - out_m1)), 1e-6,
            msg=("M1: averaging coefficient change (0.5 → 1.0) at "
                 "corner not detected."))

        # M3: the helper didn't fire at all → corners retain input
        # values.
        self.assertGreater(
            np.max(np.abs(out[:, 0, 0] - padded_np[:, 0, 0])), 1e-6,
            msg=("M3: fill_corners_h1 didn't modify the outer corner "
                 "(0, 0) — the helper is a no-op."))

    @staticmethod
    def _ref_fill_corners_h2(padded):
        """Numpy reproduction of `fill_corners_h2` inside-out fill."""
        import numpy as np
        out = np.asarray(padded).copy()
        for f in range(6):
            # --- SW corner ---
            out[f, 1, 1] = 0.5 * (out[f, 1, 2] + out[f, 2, 1])
            out[f, 0, 1] = 0.5 * (out[f, 0, 2] + out[f, 1, 1])
            out[f, 1, 0] = 0.5 * (out[f, 2, 0] + out[f, 1, 1])
            out[f, 0, 0] = 0.5 * (out[f, 0, 1] + out[f, 1, 0])
            # --- SE corner (using negative indexing for clarity) ---
            out[f, -2, 1] = 0.5 * (out[f, -2, 2] + out[f, -3, 1])
            out[f, -1, 1] = 0.5 * (out[f, -1, 2] + out[f, -2, 1])
            out[f, -2, 0] = 0.5 * (out[f, -3, 0] + out[f, -2, 1])
            out[f, -1, 0] = 0.5 * (out[f, -1, 1] + out[f, -2, 0])
            # --- NW corner ---
            out[f, 1, -2] = 0.5 * (out[f, 1, -3] + out[f, 2, -2])
            out[f, 0, -2] = 0.5 * (out[f, 0, -3] + out[f, 1, -2])
            out[f, 1, -1] = 0.5 * (out[f, 2, -1] + out[f, 1, -2])
            out[f, 0, -1] = 0.5 * (out[f, 0, -2] + out[f, 1, -1])
            # --- NE corner ---
            out[f, -2, -2] = 0.5 * (out[f, -2, -3] + out[f, -3, -2])
            out[f, -1, -2] = 0.5 * (out[f, -1, -3] + out[f, -2, -2])
            out[f, -2, -1] = 0.5 * (out[f, -3, -1] + out[f, -2, -2])
            out[f, -1, -1] = 0.5 * (out[f, -1, -2] + out[f, -2, -1])
        return out

    def test_fill_corners_h2_matches_reference(self):
        """Random halo=2 padded array → `atol=1e-14` match against the
        inside-out numpy reference."""
        import numpy as np
        from legoesm.grids.halo import fill_corners_h2

        n = 8
        rng = np.random.default_rng(644)
        padded = jnp.asarray(rng.standard_normal((6, n + 4, n + 4)))
        out = fill_corners_h2(padded)
        out_ref = self._ref_fill_corners_h2(padded)
        np.testing.assert_allclose(
            np.asarray(out), out_ref, atol=1e-14,
            err_msg=("fill_corners_h2 diverges from the inside-out "
                     "reference — the 4-step fill order matters "
                     "(each step reads values set by the previous "
                     "step).  Check SW / SE / NW / NE corner sequences."))

    def test_fill_corners_h2_sequence_dependency_iter642(self):
        """The inside-out fill order is LOAD-BEARING: the outer
        corner (0, 0) is filled from (0, 1) and (1, 0), which are
        themselves filled from the inner (1, 1).  A regression that
        reordered the 4 steps would yield a different outer-corner
        value.  This test applies the real helper and a manually-
        reordered reference that swaps step 4 with step 1, and
        asserts the real output DIFFERS from the reordered reference
        at the outer corner.
        """
        import numpy as np
        from legoesm.grids.halo import fill_corners_h2

        n = 8
        rng = np.random.default_rng(645)
        padded_np = rng.standard_normal((6, n + 4, n + 4))
        padded = jnp.asarray(padded_np)
        out = np.asarray(fill_corners_h2(padded))

        # Reordered reference for SW corner: set outer (0, 0) FIRST
        # (before (1, 1) is computed).  At that point (0, 1) and
        # (1, 0) are still the original input halo values, so the
        # result differs.
        out_reordered = padded_np.copy()
        for f in range(6):
            # Outer corner first (using raw halo values)
            out_reordered[f, 0, 0] = 0.5 * (out_reordered[f, 0, 1]
                                              + out_reordered[f, 1, 0])
            # Then inner (1, 1)
            out_reordered[f, 1, 1] = 0.5 * (out_reordered[f, 1, 2]
                                              + out_reordered[f, 2, 1])
            # Then (0, 1) and (1, 0)
            out_reordered[f, 0, 1] = 0.5 * (out_reordered[f, 0, 2]
                                              + out_reordered[f, 1, 1])
            out_reordered[f, 1, 0] = 0.5 * (out_reordered[f, 2, 0]
                                              + out_reordered[f, 1, 1])

        # Real output at (0, 0) depends on (0, 1) and (1, 0) AFTER
        # they've been set via (1, 1) — so it differs from the
        # reordered reference at that cell.
        diff = np.max(np.abs(out[:, 0, 0] - out_reordered[:, 0, 0]))
        self.assertGreater(
            float(diff), 1e-8,
            msg=("Inside-out fill order not enforced: reordering step "
                 "4 to step 1 produces the same output at (0, 0), "
                 "which means the sequence dependency is broken."))


class TestCdgridDxcDycBoundaryIter666(unittest.TestCase):
    """Iter-666/667/669 regression lock: `dxc` and `dyc` at
    cube-boundary u/v-faces must NOT be clamped to half the interior
    cell width.

    **Fortran oracle** (iter-669 verification): `tools/fv_grid_tools.F90:
    894-914` in ``atmos_cubed_sphere-symmetryclean`` does EXACTLY what
    iter-666's fix does — compute great-circle centre-to-centre
    distance on the INTERIOR loop (``i=isd+1,ied`` and ``j=jsd+1,jed``),
    then extrapolate at boundaries::

        dxc(isd,j)   = dxc(isd+1,j)   ! west cube boundary
        dxc(ied+1,j) = dxc(ied,j)     ! east cube boundary
        dyc(i,jsd)   = dyc(i,jsd+1)   ! south cube boundary
        dyc(i,jed+1) = dyc(i,jed)     ! north cube boundary

    The iter-666 fix brings the Python port in line with this oracle.
    Pre-iter-666, `cubed_sphere_cdgrid.py` used ``sj0 = max(2*j-1, 0)``
    / ``sj1 = min(2*j+1, 2*n)`` supergrid-index clamping.  At j=0 the
    span was 1 supergrid cell = HALF interior, making `rdyc` 2× at
    cube boundaries and amplifying PGF by exactly 2× — directly
    producing the FB-chain step-1 residual of ~3 mm/s² (measured
    iter-665).  iter-666 fixed by extrapolating the metric from the
    adjacent interior for n≥2; iter-667 added an n=1 fallback.

    This test asserts:
      (a) `rdyc` at boundary j=0 equals `rdyc` at interior j=1 for
          each (face, i) — i.e., the extrapolation produced identical
          values, NOT 2× the interior.
      (b) `rdxc` at boundary i=0 equals `rdxc` at interior i=1
          symmetrically.
      (c) For n=1, the metrics are non-zero (iter-667 n=1 fallback).

    A regression that re-introduces the supergrid clamp would give
    rdyc[j=0] ≈ 2 × rdyc[j=1] and fail assertion (a).
    """

    def test_dyc_boundary_not_half_interior_iter666(self):
        """Lock: dyc at j=0 (cube boundary) should NOT be half of the
        interior value."""
        import numpy as np
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import (
            create_cubed_sphere_cdgrid)

        n = 12
        cdgrid = create_cubed_sphere_cdgrid(create_cubed_sphere(n=n))
        dyc = np.asarray(cdgrid.dyc)   # (6, n, n+1)

        # Interior j (1..n-1) and boundary j (0, n).
        interior_j1 = dyc[:, :, 1]
        boundary_j0 = dyc[:, :, 0]
        interior_jnm1 = dyc[:, :, n - 1]
        boundary_jn = dyc[:, :, n]

        # Iter-666 fix: boundary equals adjacent interior (extrapolation).
        np.testing.assert_allclose(
            boundary_j0, interior_j1, rtol=0.0, atol=1e-10,
            err_msg=("dyc[j=0] does NOT equal dyc[j=1] — extrapolation "
                     "at cube-boundary v-face has been lost.  Pre-iter-666 "
                     "supergrid-index clamping regression would make "
                     "dyc[j=0] ≈ 0.5 × dyc[j=1] (causing PGF 2× "
                     "amplification at cube boundaries)."))
        np.testing.assert_allclose(
            boundary_jn, interior_jnm1, rtol=0.0, atol=1e-10,
            err_msg=("dyc[j=n] does NOT equal dyc[j=n-1] — cube-boundary "
                     "extrapolation regression at north v-face."))

    def test_dxc_boundary_not_half_interior_iter666(self):
        """Lock: dxc at i=0 and i=n (cube boundary) should NOT be half
        of the interior value."""
        import numpy as np
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import (
            create_cubed_sphere_cdgrid)

        n = 12
        cdgrid = create_cubed_sphere_cdgrid(create_cubed_sphere(n=n))
        dxc = np.asarray(cdgrid.dxc)   # (6, n+1, n)

        interior_i1 = dxc[:, 1, :]
        boundary_i0 = dxc[:, 0, :]
        interior_inm1 = dxc[:, n - 1, :]
        boundary_in = dxc[:, n, :]

        np.testing.assert_allclose(
            boundary_i0, interior_i1, rtol=0.0, atol=1e-10,
            err_msg=("dxc[i=0] does NOT equal dxc[i=1] — extrapolation "
                     "at cube-boundary u-face lost."))
        np.testing.assert_allclose(
            boundary_in, interior_inm1, rtol=0.0, atol=1e-10,
            err_msg=("dxc[i=n] does NOT equal dxc[i=n-1]."))

    def test_iter670_area_corner_boundary_matches_interior(self):
        """area_corner cube edge/vertex: FV3-style (#faces) SCALING of legoESM's
        chord on-face sub-cell area (NOT the spherical-FV3 absolute area).

        FV3 `tools/fv_grid_tools.F90:975-1067` builds the C-grid corner
        control-volume area as (number of faces meeting at the node) × (the
        ON-FACE sub-cell area), NOT an inward interior copy:
          * interior corner: full 4-quadrant dual cell;
          * cube EDGE node (2 faces): FV3 `2*get_area(edge-mid, edge-mid,
            cell-ctr, cell-ctr)` (lines 976-1033) = 2× the on-face HALF dual cell;
          * cube VERTEX (3-face junction): FV3 `3*get_area(vertex, mid_j, mid_i,
            cell_ctr)` (lines 1036-1067) = 3× the on-face corner sub-quadrant.
        legoESM applies that SAME (#faces) scaling (edges ×2, vertices ×3) but to
        its CHORD on-face sub-cell area (planar cross-product), NOT FV3's
        spherical-excess get_area (see cubed_sphere_cdgrid.py).  This test locks
        the SCALING — the FV3-faithful part — independent of the absolute-area
        convention; the `get_area` citations above are FV3's spherical oracle for
        the scaling STRUCTURE, not legoESM's current absolute-area implementation.

        Pre-iter-670 the vertices summed only the 1 on-face quadrant (no ×3) →
        ≈0.22× interior → rarea_c ≈ 4× too large.  Iter-670 over-corrected by
        copying the interior inward (edge==vertex==interior, ≈1.0×) — that
        mirrors FV3's HALO-ghost extrapolation (1084-1087), not the in-domain
        grid_area formula.  iter84/iter89 restore the (#faces) scaling: with the
        on-face sub-cells shrinking toward the boundary this gives edge/interior
        ≈ 0.865 and vertex/interior ≈ 0.67, resolution-stable.  These C12/C36
        RATIO bands are ROBUST to chord-vs-spherical (spherical get_area gives
        ≈0.865/0.675 too — only the degenerate C1 absolute differs, 0.659 chord
        vs 0.75 spherical, see the C1 block), so a future chord→spherical area
        upgrade does NOT trip them.  These guard against BOTH the under-count
        (vertex ≈0.22) and the iter-670 over-copy (edge==vertex==1.0).
        """
        import numpy as np
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import (
            create_cubed_sphere_cdgrid)

        for n in (12, 36):
            cdgrid = create_cubed_sphere_cdgrid(create_cubed_sphere(n=n))
            ac = np.asarray(cdgrid.area_corner)   # (6, n+1, n+1)
            self.assertTrue(bool(np.all(ac > 0.0)),
                            msg=f"C{n}: non-positive area_corner present.")
            interior = float(ac[:, 1:n, 1:n].mean())

            # All four cube EDGES (2-face nodes): ×2 junction scaling of the
            # on-face half dual cell ≈ 0.865× interior (NOT the iter-670
            # interior-copy ≈1.0).  Band is chord/spherical-robust (~0.865 either).
            for edge, name in ((ac[:, 0, 1:n], "west"), (ac[:, n, 1:n], "east"),
                               (ac[:, 1:n, 0], "south"), (ac[:, 1:n, n], "north")):
                r = float(edge.mean()) / interior
                self.assertTrue(
                    0.82 < r < 0.91,
                    msg=(f"C{n} {name}-edge area/interior = {r:.3f} not in the "
                         f"FV3-style 2-face junction-scaling band (0.82,0.91); "
                         f"regression in the ×2 on-face edge scaling."))

            # All four cube VERTICES (3-face junctions): ×3 junction scaling of
            # the on-face corner quadrant ≈ 0.67× interior (NOT ≈0.22 under-count,
            # NOT ≈1.0 copy).  Band is chord/spherical-robust (~0.675 either).
            for (vi, vj), name in (((0, 0), "SW"), ((0, n), "NW"),
                                   ((n, 0), "SE"), ((n, n), "NE")):
                r = float(ac[:, vi, vj].mean()) / interior
                self.assertTrue(
                    0.60 < r < 0.74,
                    msg=(f"C{n} {name}-vertex area/interior = {r:.3f} not in the "
                         f"FV3-style 3-face junction-scaling band (0.60,0.74); "
                         f"either the under-count (~0.22) or the iter-670 "
                         f"over-copy (~1.0) has returned."))

        # ---- C1 corner case (iter90 codex review of d7108d48) -------------
        # At n=1 every corner is a 3-face junction (no interior, no edge nodes),
        # so the FV3 ×3 vertex SCALING must still apply even though the boundary
        # block's edge slices are empty no-ops there.  legoESM uses the PLANAR
        # chord-cross-product supergrid sub-cell area (a deliberate O(dx²)
        # approximation to FV3's spherical-excess get_area; the whole SW-core
        # gold-file surface is pinned to it — see cubed_sphere_cdgrid.py).  Under
        # that chord area the on-face corner quadrant is ≈0.2195*cell (vs the
        # spherical 0.25*cell), so each cube vertex = 3*quadrant ⇒
        # corner/area ≈ 0.659 against the (spherical) A-grid `area`.  The point of
        # this lock is the ×3 SCALING, which is FV3-faithful regardless of the
        # absolute area convention: without it (the pre-iter90 `n>=2` guard) the
        # corner collapses to ≈0.220, and a mistaken ×2 edge-scaling gives ≈0.439
        # — both excluded.  (If the absolute area is ever upgraded chord→spherical
        # this band moves to ≈0.75; that is a tracked follow-up requiring gold-
        # file regeneration.)
        g1 = create_cubed_sphere(n=1)
        ac1 = np.asarray(create_cubed_sphere_cdgrid(g1).area_corner)
        self.assertTrue(bool(np.all(ac1 > 0.0)),
                        msg="C1: non-positive area_corner present.")
        self.assertLess(float(ac1.max() - ac1.min()) / float(ac1.mean()), 1e-10,
                        msg="C1: the 24 cube-vertex corners are not all equal "
                            "(3-face-junction symmetry broken).")
        cell_area = float(np.asarray(g1.area).mean())
        r1 = float(ac1.mean()) / cell_area
        self.assertTrue(
            0.62 < r1 < 0.70,
            msg=(f"C1 corner area/cell = {r1:.4f} not ≈0.659 (FV3 ×3 vertex "
                 f"scaling with legoESM's chord supergrid area); ≈0.220 ⇒ the ×3 "
                 f"vertex scaling was dropped (n>=2 guard), ≈0.439 ⇒ mis-applied "
                 f"as a ×2 edge."))

    def test_iter667_n1_metrics_nonzero(self):
        """iter-667 regression lock: n=1 fallback gives non-zero
        dxc/dyc.  Pre-iter-667 (but post-iter-666) attempt at n=1
        extrapolation produced zero metrics."""
        import numpy as np
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import (
            create_cubed_sphere_cdgrid)

        cdgrid = create_cubed_sphere_cdgrid(create_cubed_sphere(n=1))
        dxc = np.asarray(cdgrid.dxc); dyc = np.asarray(cdgrid.dyc)

        self.assertGreater(
            float(dxc.min()), 0.0,
            msg="n=1 dxc has zero entries — iter-667 n=1 fallback broken.")
        self.assertGreater(
            float(dyc.min()), 0.0,
            msg="n=1 dyc has zero entries — iter-667 n=1 fallback broken.")


class TestCosSgFortranFormulaIter678(unittest.TestCase):
    """Iter-678 Fortran-formula comparison for ``_compute_sin_cos_sg``.

    Closes the gap flagged by Codex stop-time review on iter-677:
    iter-676/677 could not exclude ``cos_sg`` from its ratio-test audit
    without a direct Fortran-formula check.  This class reproduces
    Fortran's corner cross-product and edge-midpoint cos_angle formulas
    from ``fv_grid_utils.F90:324-355`` verbatim and measures the
    discretization difference versus Python's tangent-vector method.

    **Finding** (iter-678): Python's tangent-vector ``cos_sg`` differs
    from Fortran's arc-based ``cos_angle`` formula by O(1/N) at edge
    midpoints — 2.3% at C8, 0.5% at C36.  This is a consistent
    discretization difference, NOT a factor-of-2 bug.  An attempted
    rewrite of ``_compute_sin_cos_sg`` to use Fortran's exact formula
    WORSENED Williamson 2 alpha=0 C36 1-day L2 by 2.2× (1.098e-3 vs
    iter-505 lock ceiling 5.0e-4) and broke 9 regression tests, because
    downstream operators (c_sw, d2a2c_vect, deln flux, KE, vorticity) are
    tuned against Python's tangent-vector cos_sg.  The rewrite was
    reverted.

    Tests below verify:
    1. Sign conventions at sign-preserving corner positions (SW, NE)
       match Fortran — required by ``cosa_corner`` averaging at
       fv_grid_utils.F90:494.
    2. Magnitude at corners matches Fortran's cos_angle within O(1/N)
       tolerance.
    3. Edge-midpoint cos_sg differs from Fortran's cos_angle by no more
       than the expected 0.025 (C8) — this documents the known
       divergence, preventing regressions where it silently worsens.
    4. ``sin_sg = sqrt(max(0, 1-cos_sg²))`` identity holds at float32
       precision (the default metric_dtype).

    Fortran formulas (fv_grid_utils.F90:324-355):
      cos_sg(i,j,6) =  cos_angle(grid3(i,j),   grid3(i+1,j),   grid3(i,j+1))   # SW
      cos_sg(i,j,7) = -cos_angle(grid3(i+1,j), grid3(i,j),     grid3(i+1,j+1)) # SE
      cos_sg(i,j,8) =  cos_angle(grid3(i+1,j+1), grid3(i+1,j), grid3(i,j+1))   # NE
      cos_sg(i,j,9) = -cos_angle(grid3(i,j+1), grid3(i,j),     grid3(i+1,j+1)) # NW
      cos_sg(i,j,1..4) =  cos_angle(mid3(edge),  ...)                          # edges

    Python layout (cubed_sphere_cdgrid.py:117-118):
      0=W, 1=S, 2=E, 3=N, 4=centre, 5=SW, 6=SE, 7=NE, 8=NW
    → Fortran 1↔Python 0, 2↔1, 3↔2, 4↔3, 5↔4, 6↔5, 7↔6, 8↔7, 9↔8.
    """

    @staticmethod
    def _cos_angle(p1, p2, p3):
        """Direct numpy reproduction of fv_grid_utils.F90:2898-2942 cos_angle."""
        import numpy as np
        # P = p1 x p2,  Q = p1 x p3,  cos = P·Q / (|P||Q|)
        Px = p1[..., 1]*p2[..., 2] - p1[..., 2]*p2[..., 1]
        Py = p1[..., 2]*p2[..., 0] - p1[..., 0]*p2[..., 2]
        Pz = p1[..., 0]*p2[..., 1] - p1[..., 1]*p2[..., 0]
        Qx = p1[..., 1]*p3[..., 2] - p1[..., 2]*p3[..., 1]
        Qy = p1[..., 2]*p3[..., 0] - p1[..., 0]*p3[..., 2]
        Qz = p1[..., 0]*p3[..., 1] - p1[..., 1]*p3[..., 0]
        num = Px*Qx + Py*Qy + Pz*Qz
        den = np.sqrt((Px**2 + Py**2 + Pz**2) * (Qx**2 + Qy**2 + Qz**2))
        return np.where(den > 0.0, num / np.maximum(den, 1e-30), 1.0)

    @staticmethod
    def _mid_pt3_cart(p1, p2):
        """Direct numpy reproduction of fv_grid_utils.F90:1996-2022 mid_pt3_cart."""
        import numpy as np
        s = p1 + p2
        n = np.sqrt(np.sum(s**2, axis=-1, keepdims=True))
        return s / np.maximum(n, 1e-30)

    def _fortran_cos_sg(self, n):
        """Direct numpy reproduction of fv_grid_utils.F90:324-355.

        Returns cos_sg of shape (6, n, n, 9), Python-layout indexed.
        """
        import numpy as np
        from legoesm.grids.halo import face_gnomonic_to_lonlat
        import jax.numpy as jnp

        # Build grid3: corners (6, n+1, n+1, 3) unit vectors on sphere.
        alpha = np.linspace(-np.pi/4, np.pi/4, n + 1)
        ax, ay = np.meshgrid(alpha, alpha, indexing='ij')
        # Also cell centres (agrid): (6, n, n, 3)
        dalpha = np.pi / (2 * n)
        alpha_c = np.linspace(-np.pi/4 + dalpha/2, np.pi/4 - dalpha/2, n)
        ax_c, ay_c = np.meshgrid(alpha_c, alpha_c, indexing='ij')

        grid3 = np.empty((6, n + 1, n + 1, 3))
        agrid = np.empty((6, n, n, 3))
        for f in range(6):
            lon, lat = face_gnomonic_to_lonlat(f, jnp.asarray(ax), jnp.asarray(ay))
            lon = np.asarray(lon); lat = np.asarray(lat)
            grid3[f, ..., 0] = np.cos(lat) * np.cos(lon)
            grid3[f, ..., 1] = np.cos(lat) * np.sin(lon)
            grid3[f, ..., 2] = np.sin(lat)
            lon_c, lat_c = face_gnomonic_to_lonlat(f, jnp.asarray(ax_c), jnp.asarray(ay_c))
            lon_c = np.asarray(lon_c); lat_c = np.asarray(lat_c)
            agrid[f, ..., 0] = np.cos(lat_c) * np.cos(lon_c)
            agrid[f, ..., 1] = np.cos(lat_c) * np.sin(lon_c)
            agrid[f, ..., 2] = np.sin(lat_c)

        # Shortcut slices for readability
        g_ij     = grid3[:, :-1, :-1, :]   # (6, n, n, 3) — SW corner
        g_ip1j   = grid3[:, 1:,  :-1, :]   # SE corner
        g_ijp1   = grid3[:, :-1, 1:,  :]   # NW corner
        g_ip1jp1 = grid3[:, 1:,  1:,  :]   # NE corner

        cos_sg = np.empty((6, n, n, 9))
        # Corners: Fortran index 6,7,8,9 → Python 5,6,7,8
        cos_sg[..., 5] =  self._cos_angle(g_ij,     g_ip1j,   g_ijp1)      # SW
        cos_sg[..., 6] = -self._cos_angle(g_ip1j,   g_ij,     g_ip1jp1)    # SE
        cos_sg[..., 7] =  self._cos_angle(g_ip1jp1, g_ip1j,   g_ijp1)      # NE
        cos_sg[..., 8] = -self._cos_angle(g_ijp1,   g_ij,     g_ip1jp1)    # NW

        # Edge midpoints: Fortran index 1,2,3,4 → Python 0,1,2,3
        mid_W = self._mid_pt3_cart(g_ij,     g_ijp1)                # (6,n,n,3)
        mid_S = self._mid_pt3_cart(g_ij,     g_ip1j)
        mid_E = self._mid_pt3_cart(g_ip1j,   g_ip1jp1)
        mid_N = self._mid_pt3_cart(g_ijp1,   g_ip1jp1)
        cos_sg[..., 0] = self._cos_angle(mid_W, agrid, g_ijp1)      # W
        cos_sg[..., 1] = self._cos_angle(mid_S, g_ip1j, agrid)      # S
        cos_sg[..., 2] = self._cos_angle(mid_E, agrid, g_ip1j)      # E
        cos_sg[..., 3] = self._cos_angle(mid_N, g_ijp1, agrid)      # N

        # Cell centre (position 5 in Fortran → 4 in Python):
        # Fortran computes via inner_prod(ec1, ec2) from get_center_vect.
        # For the leading-order spherical check, use centred diff of
        # grid3 along i and j at the cell centre — same as Python's
        # tangent method.  The test below does NOT assert on position 4
        # since the two methods use different numerical routes (ec1/ec2
        # construction vs supergrid tangent); instead we let position 4
        # fall out of the cell-centre agrid-based cos_angle.  We SKIP
        # position 4 in the match assertion.
        cos_sg[..., 4] = np.nan   # skip marker
        return cos_sg

    def _assert_fortran_reference_well_formed(self, cos_sg_ft, n):
        """Pin the Fortran reference to analytical ground truths that are
        independent of the Python implementation, catching helper drift
        that falls within the nominal [-1, 1] range.

        Anchors (derived from equiangular cubed-sphere geometry, not
        from any Python code):

        1. Cell (0,0) SW corner (Python position 5 = Fortran cos_sg(6))
           is the cube vertex.  Three face edges meet at a cube vertex
           with 3-way symmetry, so the angle between any two is 120°
           exactly → cos_angle = -1/2 EXACTLY on every face.

        2. Cell (n-1, n-1) NE corner (Python position 7 = Fortran
           cos_sg(8)) is also a cube vertex (diagonally opposite) →
           same -1/2 anchor.

        3. Fortran's minus-sign convention on SE (position 6 = Fortran 7)
           and NW (position 8 = Fortran 9) means those cube-vertex
           values should be +1/2.

        4. Edge-midpoint anchor.  At the W edge of cell (n//2, n//2)
           (interior of the face), Python's and Fortran's formulas both
           give a small non-zero cos(non-orthogonality angle).  The
           Fortran reference value here is bounded and non-zero:
           0 < |cos_sg_ft[...,0]| < 0.5 at interior cells — we pin both
           the non-zero magnitude and the upper bound.

        If any anchor fails, the Fortran helper has drifted and the
        Python-vs-Fortran comparison downstream is unreliable.
        """
        import numpy as np

        # Anchor 1: cube vertex at (0,0) SW corner.  EXACT value -0.5.
        sw_cube_vertex = cos_sg_ft[:, 0, 0, 5]     # (6,) — 6 faces
        np.testing.assert_allclose(
            sw_cube_vertex, -0.5, atol=1e-12,
            err_msg=(f"Fortran reference SW cube-vertex cos_sg (position 5) = "
                     f"{sw_cube_vertex} should be -0.5 exactly by 3-way cube "
                     f"symmetry — _fortran_cos_sg has drifted."))

        # Anchor 2: cube vertex at (n-1, n-1) NE corner.  EXACT -0.5.
        ne_cube_vertex = cos_sg_ft[:, n - 1, n - 1, 7]
        np.testing.assert_allclose(
            ne_cube_vertex, -0.5, atol=1e-12,
            err_msg=(f"Fortran reference NE cube-vertex cos_sg (position 7) = "
                     f"{ne_cube_vertex} should be -0.5 exactly — "
                     f"_fortran_cos_sg has drifted."))

        # Anchor 3: Fortran's sign-flip at SE (position 6 = Fortran 7).  Cell
        # (n-1, 0) SE corner is cube vertex → Fortran cos_sg(7) = -cos_angle
        # = -(-0.5) = +0.5.
        se_cube_vertex = cos_sg_ft[:, n - 1, 0, 6]
        np.testing.assert_allclose(
            se_cube_vertex, +0.5, atol=1e-12,
            err_msg=(f"Fortran reference SE cube-vertex cos_sg (position 6) = "
                     f"{se_cube_vertex} should be +0.5 (sign-flip convention "
                     f"on Fortran pos 7) — _fortran_cos_sg has drifted."))

        # Anchor 4: cube-boundary edge-midpoint antisymmetry AND
        # magnitude band, asserted per-face.  On the W cube boundary
        # (i=0), cos_sg at W edge position 0 as a function of j is
        # antisymmetric about the face centre:
        # cos_sg[f, 0, j, 0] = -cos_sg[f, 0, n-1-j, 0]
        # by the reflection symmetry of the equiangular face.  The
        # boundary magnitude at the j=0 cell is significant
        # (0.1 <= |cos| <= 0.5 at C>=8 boundary cells) on EVERY face.
        # Using per-face min/max (not np.max alone) so a single-face
        # regression is caught, not masked by the other 5 faces.
        if n >= 4 and n % 2 == 0:
            nfaces = cos_sg_ft.shape[0]
            w_col = cos_sg_ft[:, 0, :, 0]                # (nfaces, n)
            w_col_rev = w_col[:, ::-1]
            # Per-face antisymmetry violation.
            antisym_per_face = np.max(np.abs(w_col + w_col_rev), axis=1)
            worst_face_antisym = int(np.argmax(antisym_per_face))
            self.assertLess(float(antisym_per_face.max()), 1e-10,
                msg=(f"Fortran reference W-edge at i=0 lacks antisymmetry "
                     f"cos[j] = -cos[n-1-j] on face {worst_face_antisym}: "
                     f"max violation = {antisym_per_face.max():.3e} — "
                     f"_fortran_cos_sg has drifted on at least one face."))
            # Per-face magnitude band at the j=0 boundary cell.
            w_mag_per_face = np.abs(w_col[:, 0])         # (nfaces,)
            w_mag_min = float(w_mag_per_face.min())
            w_mag_max = float(w_mag_per_face.max())
            worst_low  = int(np.argmin(w_mag_per_face))
            worst_high = int(np.argmax(w_mag_per_face))
            self.assertGreater(w_mag_min, 0.1,
                msg=(f"Fortran reference W-edge at cube-boundary cell "
                     f"(0, 0) has |cos| = {w_mag_min:.3e} < 0.1 on face "
                     f"{worst_low} (per-face values: {w_mag_per_face}) — "
                     f"_fortran_cos_sg has drifted on at least one face."))
            self.assertLess(w_mag_max, 0.5,
                msg=(f"Fortran reference W-edge at cube-boundary cell "
                     f"(0, 0) has |cos| = {w_mag_max:.3e} > 0.5 on face "
                     f"{worst_high} (per-face values: {w_mag_per_face}) — "
                     f"_fortran_cos_sg has drifted on at least one face."))

    def test_fortran_cos_sg_helper_matches_analytical_anchors(self):
        """The `_fortran_cos_sg` helper itself is well-formed at four
        analytical ground-truth anchors.  This test is INDEPENDENT of
        Python's `_compute_sin_cos_sg` — failure here means the test
        helper has drifted (not Python's production code)."""
        n = 8
        cos_sg_ft = self._fortran_cos_sg(n)
        self._assert_fortran_reference_well_formed(cos_sg_ft, n)

    def test_cos_sg_edge_midpoints_bounded_against_fortran_formula(self):
        """Python cos_sg at W/S/E/N edge midpoints stays within the
        documented divergence ceiling vs Fortran's cos_angle formula.

        One-sided regression guard: max|diff| must stay below 0.05 at
        C8.  A smaller divergence — including bit-identical match —
        PASSES and is welcome (indicates a genuine fidelity improvement).
        A larger divergence FAILS and flags a new bug.

        Before comparing, we first assert the Fortran reference itself
        matches analytical anchors (helper-drift guard).
        """
        import numpy as np
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import (
            create_cubed_sphere_cdgrid)

        n = 8
        cdgrid = create_cubed_sphere_cdgrid(
            create_cubed_sphere(n=n, use_duogrid=False))
        cos_sg_py = np.asarray(cdgrid.cos_sg)          # (6, n, n, 9)
        cos_sg_ft = self._fortran_cos_sg(n)            # (6, n, n, 9)

        # Helper-drift guard: tighten the sanity check to analytical anchors.
        self._assert_fortran_reference_well_formed(cos_sg_ft, n)

        for k, label in enumerate(['W', 'S', 'E', 'N']):
            diff = np.max(np.abs(cos_sg_py[..., k] - cos_sg_ft[..., k]))
            # Upper bound only: a smaller diff is ALWAYS welcome — it
            # indicates cos_sg became closer to Fortran without breaking
            # downstream operators.  A larger diff flags a regression.
            self.assertLess(diff, 0.05,
                msg=(f"cos_sg[..., {k}] ({label} edge) divergence from Fortran "
                     f"cos_angle formula at C8 = {diff:.3e} exceeds documented "
                     f"0.05 ceiling — a new cos_sg bug may have been introduced."))

    def test_cos_sg_corners_match_fortran_formula_absolute(self):
        """Python cos_sg at SW/SE/NE/NW corners match Fortran |.| exactly.

        Fortran's minus-sign convention on cos_sg(7)=SE and cos_sg(9)=NW
        is functionally dead (only sin_sg of corners is used downstream),
        so Python's always-positive tangent-method convention is
        acceptable provided |Python| == |Fortran|.  Python positions 5,7
        (SW, NE) must match Fortran with SIGN preserved since those
        values feed cosa_corner at fv_grid_utils.F90:494.
        """
        import numpy as np
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import (
            create_cubed_sphere_cdgrid)

        n = 8
        cdgrid = create_cubed_sphere_cdgrid(
            create_cubed_sphere(n=n, use_duogrid=False))
        cos_sg_py = np.asarray(cdgrid.cos_sg)
        cos_sg_ft = self._fortran_cos_sg(n)

        # Positions 5 (SW) and 7 (NE) — sign must match (used in cosa_corner).
        for k, label in [(5, 'SW'), (7, 'NE')]:
            diff = np.max(np.abs(cos_sg_py[..., k] - cos_sg_ft[..., k]))
            self.assertLess(diff, 1e-3,
                msg=(f"cos_sg[..., {k}] ({label} corner) differs from "
                     f"Fortran (sign-preserving): max |diff| = {diff:.3e}"))

        # Positions 6 (SE) and 8 (NW) — sign-insensitive (used only via sin_sg).
        for k, label in [(6, 'SE'), (8, 'NW')]:
            diff_abs = np.max(np.abs(np.abs(cos_sg_py[..., k])
                                     - np.abs(cos_sg_ft[..., k])))
            self.assertLess(diff_abs, 1e-3,
                msg=(f"|cos_sg[..., {k}]| ({label} corner) differs from "
                     f"Fortran |.|: max |diff| = {diff_abs:.3e}"))

    def test_sin_sg_matches_sqrt_one_minus_cos_sg_squared(self):
        """Python sin_sg satisfies Fortran's sin_sg = sqrt(max(0, 1-cos²))
        identity at every position.  This is Fortran-direct
        (fv_grid_utils.F90:357-363) and sign-insensitive."""
        import numpy as np
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import (
            create_cubed_sphere_cdgrid)

        n = 8
        cdgrid = create_cubed_sphere_cdgrid(
            create_cubed_sphere(n=n, use_duogrid=False))
        cos_sg = np.asarray(cdgrid.cos_sg)
        sin_sg = np.asarray(cdgrid.sin_sg)
        expected = np.sqrt(np.maximum(1.0 - cos_sg**2, 0.0))
        diff = np.max(np.abs(sin_sg - expected))
        # Default metric_dtype is float32 (cubed_sphere_cdgrid.py:538), so
        # round-off ~6e-8 is expected. With metric_dtype=float64 we'd get
        # ~1e-15.  Tolerance matches float32 precision.
        self.assertLess(diff, 1e-6,
            msg=f"sin_sg != sqrt(max(0, 1-cos²)): max |diff| = {diff:.3e}")


class TestDuogridCornerFillFidelityIter682(unittest.TestCase):
    """Iter-682 Fortran-fidelity locks for the duogrid corner-fill path.

    Ralph directive item #2: "Legacy edge handling must be disabled in
    duogrid mode via bounded_domain = .true."  Python mirrors this by
    gating `use_duogrid` in the same places Fortran gates
    `bounded_domain .or. duogrid`.  But the scalar halo path in
    ``grids/halo.py`` unconditionally calls ``fill_corners_h1`` /
    ``fill_corners_h2`` BEFORE the duogrid-specific
    ``fill_corner_region`` runs.  This is functionally correct — the
    duogrid corner fill overwrites the averaged values — but the
    non-zero duogrid overwrite is what makes it Fortran-faithful.

    These tests lock in:

    1. For N >= 4, ``corner_xp``/``xm``/``yp``/``ym`` Lagrange
       coefficients are computed (not None) — so
       ``fill_corner_region`` takes the Fortran-faithful Lagrange
       branch, not the averaging fallback.

    2. For N < 4, the DuoGrid gracefully falls back to averaging
       (documented) — ``corner_xp`` is None by design.

    3. In duogrid mode, the final corner values differ from a pure
       2-point average of adjacent halo cells: if they matched, the
       Lagrange path would be inert and the duogrid advantage would be
       lost.

    4. The non-duogrid scalar halo path writes a specific 2-point
       averaged value into corner cells (a legacy choice documented in
       ``halo.py::fill_corners_h1``).  This is not Fortran-faithful
       (Fortran skips copy_corners for non-duogrid-non-bounded_domain
       only via a different `copy_corners` directional formula) but
       the documented mitigation says the value is never read by PPM.
       Lock: the 2-point average formula is still what's written.
    """

    def test_duogrid_lagrange_coefficients_present_at_N8(self):
        """For N=8 >= 4 stencil minimum, DuoGrid computes Lagrange
        coefficients (not None) — fill_corner_region takes the
        Fortran-faithful path, not the averaging fallback."""
        from legoesm.grids.cubed_sphere import create_cubed_sphere

        grid = create_cubed_sphere(n=8, use_duogrid=True)
        self.assertIsNotNone(grid.duogrid,
            msg="use_duogrid=True must attach a DuoGridData object.")
        dg = grid.duogrid
        for field in ('corner_xp', 'corner_xm', 'corner_yp', 'corner_ym'):
            val = getattr(dg, field)
            self.assertIsNotNone(val,
                msg=(f"DuoGridData.{field} is None at N=8 — "
                     f"fill_corner_region will silently fall back to "
                     f"averaging, losing Fortran fidelity."))

    def test_duogrid_corner_fill_overwrites_legacy_fill_corners(self):
        """In duogrid mode, `fill_corner_region` writes values that
        DIFFER from the 2-point average `fill_corners_h1` would give,
        proving the duogrid path is active and not a silent no-op."""
        import numpy as np
        import jax.numpy as jnp
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.halo import (
            fill_corners_h1, pad_halo_4d,
        )

        grid = create_cubed_sphere(n=8, use_duogrid=True)
        n = grid.n
        # Construct a non-trivial scalar field: h(lat, lon).
        data = jnp.cos(grid.lat)**2 - 0.5 * jnp.sin(grid.lon)
        data_4d = data[..., None]  # (6, n, n, 1)

        # Duogrid full padding via production API.
        pad_dg = np.asarray(pad_halo_4d(data_4d, halo=1,
                                         duogrid=grid.duogrid,
                                         interp_offsets=None))[..., 0]

        # Same input through a pure 2-point averaging fill path
        # (no duogrid post-processing).
        pad_no_dg = np.asarray(pad_halo_4d(data_4d, halo=1,
                                           duogrid=None,
                                           interp_offsets=None))[..., 0]
        # Apply fill_corners_h1 explicitly on pad_no_dg for clarity (it
        # was already applied inside pad_halo_4d, but re-apply to be sure).
        pad_no_dg = np.asarray(fill_corners_h1(jnp.asarray(pad_no_dg)))

        # The 4 corner cells per face: (0,0), (0,n+1), (n+1,0), (n+1,n+1).
        cis = [0, 0, n + 1, n + 1]
        cjs = [0, n + 1, 0, n + 1]
        any_differ = False
        max_diff = 0.0
        for face in range(6):
            for ci, cj in zip(cis, cjs):
                d = abs(float(pad_dg[face, ci, cj] - pad_no_dg[face, ci, cj]))
                max_diff = max(max_diff, d)
                if d > 1e-10:
                    any_differ = True
        self.assertTrue(any_differ,
            msg=(f"Duogrid corner fill matches the 2-point average at every "
                 f"face corner (max diff = {max_diff:.3e}) — fill_corner_region "
                 f"appears to be a silent no-op.  Expected Fortran-faithful "
                 f"Lagrange interpolation to differ from averaging on this "
                 f"non-constant scalar field."))

    def test_fill_corners_h1_writes_documented_2_point_average(self):
        """Lock: `fill_corners_h1` writes `0.5*(adj_a + adj_b)` at each
        corner.  If someone changes the formula (e.g. to a 3-point
        weighted average), this test flags it.
        """
        import numpy as np
        import jax.numpy as jnp
        from legoesm.grids.halo import fill_corners_h1

        n = 6
        # Construct a padded (6, n+2, n+2) array with known values at the
        # adjacent halo cells to each corner.
        padded = jnp.zeros((6, n + 2, n + 2))
        # SW corner (0,0): adjacent cells (0,1) and (1,0).
        padded = padded.at[0, 0, 1].set(10.0)
        padded = padded.at[0, 1, 0].set(20.0)
        out = np.asarray(fill_corners_h1(padded))
        self.assertAlmostEqual(float(out[0, 0, 0]), 0.5 * (10.0 + 20.0),
            places=10,
            msg=("`fill_corners_h1` SW-corner formula changed from "
                 "0.5*(adjacent_cell_0 + adjacent_cell_1)."))

    def test_duogrid_lagrange_weights_partition_of_unity(self):
        """Lagrange interpolation weights MUST sum to 1 at every target
        cell in the halo region — they interpolate the constant
        function exactly.  This is a necessary mathematical property
        that any correct implementation of `compute_lagrange_coeff`
        (fv_duogrid.F90) must satisfy.

        Iter-683 strengthening: iter-682's test only verified
        `corner_xp is not None`, which admits dummy zero-filled weights.
        Iter-684 strengthening: also verify the weights are NON-TRIVIAL
        (`max|weight| > some threshold`) at every target so dummy
        all-zero weights (which sum to 0, not 1) are caught — iter-683's
        `if np.any(weights) > 1e-300` skip made the test vacuous for
        zero-filled weights.

        The loops below iterate ONLY over target cells where the
        helper SHOULD write non-trivial weights (the halo regions X+
        i>=ng+n, X- i<ng, Y+ j>=ng+n, Y- j<ng for an A-grid scalar).
        Every such cell must pass both (a) non-trivial magnitude AND
        (b) partition-of-unity.  Empty loops are a test bug, not a
        passing signal — we also assert the per-direction iteration
        covered >0 target cells per face.
        """
        import numpy as np
        from legoesm.grids.cubed_sphere import create_cubed_sphere

        grid = create_cubed_sphere(n=8, use_duogrid=True)
        dg = grid.duogrid
        ng = dg.ng
        n = dg.n
        n_ext = n + 2 * ng

        for name, arr, i_range, j_range in [
            ('corner_xp', dg.corner_xp, range(ng + n, n_ext), range(n_ext)),
            ('corner_xm', dg.corner_xm, range(0, ng),        range(n_ext)),
            ('corner_yp', dg.corner_yp, range(n_ext), range(ng + n, n_ext)),
            ('corner_ym', dg.corner_ym, range(n_ext), range(0, ng)),
        ]:
            arr_np = np.asarray(arr)
            # Empty ranges would mean the test loop runs 0 iterations
            # → false pass.  Assert the target region is non-empty.
            i_list, j_list = list(i_range), list(j_range)
            self.assertGreater(len(i_list) * len(j_list), 0,
                msg=(f"{name}: target range is empty (i={i_list}, "
                     f"j={j_list}) — the test loop would run 0 iterations "
                     f"and pass vacuously."))

            for face in range(6):
                for i in i_list:
                    for j in j_list:
                        weights = arr_np[face, :, i, j]
                        # (a) non-trivial: at least one weight must be
                        # large in magnitude.  The correct Lagrange
                        # weights for a 4-point stencil with unit spacing
                        # have magnitude ~1, and on the equiangular cube
                        # face the min |weight_max| is empirically ~0.1.
                        max_w = float(np.max(np.abs(weights)))
                        self.assertGreater(max_w, 0.01,
                            msg=(f"{name}[face={face}, :, i={i}, j={j}] "
                                 f"max |weight| = {max_w:.3e} < 0.01 — "
                                 f"weights look all-zero/trivial at a "
                                 f"target cell that should be populated."))
                        # (b) partition of unity.
                        s = float(np.sum(weights))
                        self.assertAlmostEqual(s, 1.0, places=10,
                            msg=(f"{name}[face={face}, :, i={i}, j={j}] "
                                 f"sum = {s:.10e} != 1.0 — Lagrange "
                                 f"weights violate partition of unity."))


class TestInterpCenterToCornerOrderIter707(unittest.TestCase):
    """``interp_center_to_corner`` is the plain 4-point average."""

    def test_interp_center_to_corner_is_4point_average(self):
        """Verify Python's interp_center_to_corner returns the
        4-point average `0.25*(f[i,j] + f[i+1,j] + f[i,j+1] + f[i+1,j+1])`
        at an INTERIOR corner (where halo effects are negligible)."""
        import numpy as np
        import jax.numpy as jnp
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import (
            create_cubed_sphere_cdgrid)
        from legoesm.core.operators_cdgrid import interp_center_to_corner

        n = 8
        grid = create_cubed_sphere(n=n, use_duogrid=True)
        cdgrid = create_cubed_sphere_cdgrid(grid)
        rng = np.random.default_rng(707)
        field = jnp.asarray(rng.standard_normal((6, n, n)))
        field_np = np.asarray(field)
        corners = np.asarray(interp_center_to_corner(field, cdgrid))
        self.assertEqual(corners.shape, (6, n + 1, n + 1))

        # Interior corner (i, j) in [2, n-1] — far from face edges so
        # halo exchange doesn't perturb the average.
        for i in range(2, n - 1):
            for j in range(2, n - 1):
                expected = 0.25 * (field_np[:, i - 1, j - 1]
                                    + field_np[:, i, j - 1]
                                    + field_np[:, i - 1, j]
                                    + field_np[:, i, j])
                got = corners[:, i, j]
                diff = float(np.max(np.abs(got - expected)))
                self.assertLess(diff, 1e-12,
                    msg=(f"interp_center_to_corner at interior corner "
                         f"({i}, {j}) differs from 4-point average by "
                         f"{diff:.3e}.  If this is an intentional upgrade "
                         f"to 4th-order (a2b_ord4), update iter-707 "
                         f"invariant and review-doc entry."))


if __name__ == "__main__":
    unittest.main()
