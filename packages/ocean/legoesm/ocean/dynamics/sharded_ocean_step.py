r"""Multi-GPU SPMD step for the lat-lon C-grid ocean (latlon / tripole).

Wraps ``LatLonCGridOceanModel.step`` in ``jax.shard_map`` over a 1-D ``"lat"``
device mesh, so the ocean state is partitioned by latitude band across devices
(eORCA025 ¼° needs ~141 GiB — fits 32 GiB GPUs at N>=5 bands). The dynamics
operators are element-wise / local-stencil and the in-step halo exchange routes
through the SPMD band body once ``activate_latlon_spmd_halo(mesh)`` is armed; the
barotropic PCG reductions already dispatch to ``batch_psum_spmd`` on ``"lat"``
(``barotropic_common._global_dot_batch``). This is the ocean analogue of the
cubed-sphere ``parallel.sharded_dynamics.make_sharded_step``.

Architecture (the two non-trivial pieces — see ``omip-multinode-spmd-scope``):

* GRID = **replicated-stacked, indexed** (Structure A). The ``N`` band
  geometries are built host-side (``build_band_grids``), their ARRAY fields are
  ``jnp.stack``-ed into a replicated pytree, and the in-``shard_map`` body picks
  its own band by ``jax.lax.axis_index("lat")``. The grid is 2-D/small so
  replication is cheap, and this AVOIDS staggered-sharding the grid (the v-row
  is ``n_lat+1``, coprime with ``n_lat`` for ``N>1``). The
  ``LatLonCGridGeometry`` SCALAR fields (``n_lat``, ``n_lon``, ``radius``,
  ``dlon``, ``dlat``, ``fold``) stay STATIC python values — they gate trace-time
  ``if``\ s and ``jnp.zeros((n_lat, ...))`` shape builds, so a traced ``n_lat``
  would break the step. Only the ``jax.Array`` fields are stacked/indexed; each
  band geometry is rebuilt as ``template._replace(**indexed_arrays)`` so the
  scalars come from a band template (all bands share ``n_lat_local = n_lat/N``).

* STATE = cell fields shard ``P("lat")``; the STAGGERED ``v`` / ``v_mask``
  (shape ``(n_lat+1, n_lon, ...)``) use the **band-local v-faces** layout
  (Structure B). The sharded state carries ``v_lower = v[0:n_lat]`` (``n_lat``
  rows, ``P("lat")`` — the top pole row ``v[n_lat]`` is a 0 wall on the regular
  grid and is dropped). In-body, band ``r`` reconstructs its ``nl+1`` v-faces by
  ``ppermute``-ing band ``r+1``'s first ``v_lower`` row (= global ``v[e]``) up as
  its north boundary row; the north band's non-target receives the pole-wall 0.
  After ``model.step`` the result's ``nl+1`` v is converted back to the ``nl``-row
  ``v_lower`` representation (drop the boundary row, owned by band ``r+1``).

Correctness is gated by ``tests/parallel/test_latlon_ocean_spmd_step.py`` (N-step
tol-match vs the single-device step). Pure-dynamics (no host-loop coupling): the
OMIP host post-step updates (ice / SSS-restore / geothermal) are NOT inside this
wrapper — they need separate gather/scatter or jax-porting (see
[[omip-multinode-spmd-scope]]).
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.parallel.geometry_consistency import (
    FLAG_ABSENT, addressable_shard_put, assert_flags_agree,
    assert_pytree_bytes_equal, assert_schema_agrees, checked_shard_put,
    coerce_bool, coerce_count, config_digest48, mesh_axis_terms, name_digest48,
    tree_schema_digest48)
from jax.sharding import NamedSharding, PartitionSpec as P

from legoesm.parallel.shard_map_compat import shard_map

from legoesm.parallel.latlon_spmd import (
    activate_latlon_spmd_halo,
    latlon_band_perms,
    reconstruct_vface_lower_multi,
)

# Per-device band grids: the SPMD wrapper REUSES the tested band slicers from
# ``legoesm.parallel.latlon_mpi`` rather than a bespoke slice — they already
# handle the staggered v-row (n_lat+1), the bipolar-fold localization (the
# northernmost band keeps the active ``fold``; interior bands get
# ``fold_j=cap_j=-1`` so the pad_ns_* operators fall through to the band halo
# instead of folding their own last row), AND keep ``total_area`` GLOBAL (the
# area-weighted-mean denominator must not become band-local).  Build a band
# layout with ``make_latlon_band_layout(rank, n_dev, n_lat, n_lon, fold)`` then
# call ``slice_cgrid_geometry_to_band(geom, layout)``, on a regular lat-lon grid
# with ``geom = ensure_geometry(grid)`` of the GLOBAL grid: ``ensure_geometry`` of
# a band gives its end v-faces zero width, a wall at the cut.
# latlon_mpi defers its ``from mpi4py import MPI`` to function scope, so these
# pure slicers import without requiring mpi4py.  See omip-multinode-spmd-scope.

# The LatLonCGridGeometry fields that MUST stay static python scalars (they gate
# trace-time ``if``-s + ``jnp.zeros`` shape builds): never stacked/indexed.  The
# ``fold`` is a FoldDescriptor whose ``is_active``/``fold_j``/``cap_j`` are python
# ints/bools used at trace time; on a regular grid the fold is inactive and
# identical on every band, so taking it from the band template is exact.  Every
# OTHER LatLonCGridGeometry field is a ``jax.Array`` and IS stacked/indexed.
_GEOM_STATIC_FIELDS = frozenset(
    {"n_lat", "n_lon", "radius", "dlon", "dlat", "fold"}
)

# State fields that are staggered on the v-grid (leading dim n_lat+1): carried in
# the sharded state as ``v_lower = field[0:n_lat]`` (P("lat")) and reconstructed
# to the band's nl+1 faces in-body.  All OTHER array state fields are cell/u
# leading-dim n_lat and shard P("lat") directly.
#
# ``mass_flux_v`` (#1442 ``store_mass_flux``, codex RED 3) belongs here for the
# same reason ``v`` does -- it IS a v-face field.  Omitting it gave it the CELL
# spec, so its n_lat+1 leading dim was neither split by the band slicer nor
# reconstructed in-body: an immediate divisibility error at best, a silently
# misaligned flux at worst.  The drop/re-append-zero round-trip is valid for it
# on the same grounds as ``v``: ``mass_flux_v = h_v_old * v_corrected *
# v_mask_3d`` and the pole-wall ``v_mask[n_lat] == 0``, so the top row it
# reconstructs as zero IS zero.  ``mass_flux_u`` is a u-face field (leading dim
# n_lat, like ``u``) and correctly takes the default cell sharding.
_V_STAGGERED_STATE_FIELDS = ("v", "v_mask", "mass_flux_v",
                             "salt_flux_v_int")


def _geom_array_field_names(geom):
    """The ``jax.Array`` field names of a ``LatLonCGridGeometry`` (everything
    except the static scalars + the ``fold`` descriptor).  Order-stable
    (the NamedTuple field order) so the host stack and the in-body index agree."""
    names = []
    for name in geom._fields:
        if name in _GEOM_STATIC_FIELDS:
            continue
        val = getattr(geom, name)
        if isinstance(val, (jax.Array, np.ndarray)):
            names.append(name)
    return names


def _lat_spec(x):
    """Lat-band PartitionSpec for an array leaf: shard axis 0, replicate rest."""
    nd = int(getattr(x, "ndim", np.ndim(x)))
    if nd < 1:
        return P()                     # scalar -> replicated
    return P("lat", *((None,) * (nd - 1)))


def ocean_step_body(model, state, dt, *, grid, vertex_mask,
                    freshwater=None, surface_forcing=None, sponge=None,
                    t_seconds=None, z_coord=None, iwm_fields=None, config=None):
    """Run ONE ocean step via the model's NON-jitted body (``_step_impl`` /
    ``_ab2_step`` + the static-gated post-steps), the un-jitted twin of
    ``LatLonCGridOceanModel._step_jitted``.

    The shard_map body must call THIS, not ``model.step`` — ``model.step`` goes
    through ``_step_jitted`` (``@jax.jit``), a NESTED jit that takes ``grid`` as a
    TRACED argument, so the band geometry's STATIC scalars (``fold.is_active``,
    ``fold.fold_j``, ``n_lat`` …) become tracers and the operators' trace-time
    ``if fold.is_active`` / ``jnp.zeros((n_lat, …))`` blow up
    (``TracerBoolConversionError``).  shard_map already provides the JIT boundary,
    so running the un-jitted body keeps ``grid`` a concrete Python-scalar-carrying
    pytree inside the single trace — the model docstring's own "call ``_step_impl``
    directly inside an outer JIT context" guidance.

    Mirrors ``_step_jitted``'s dispatch verbatim (outer_integrator branch +
    polar-filter / freeze-floor static gates) so a config that
    enables any post-step op runs it identically under SPMD.  ``_step_jitted``
    stays the production single-device shim; this is its body without the wrapper.
    """
    _oi = getattr(model.config, "outer_integrator", "forward_euler")
    if _oi not in ("forward_euler", "ab2"):
        raise ValueError(
            "config.outer_integrator must be 'forward_euler' or 'ab2', "
            f"got {_oi!r}")
    if _oi == "ab2":
        if model.config.tracer_time_integrator == "ab2":
            raise ValueError(
                "outer_integrator='ab2' double-counts with "
                "tracer_time_integrator='ab2'; set the inner one to 'euler'.")
        new_state = model._ab2_step(
            state, dt, freshwater=freshwater,
            surface_forcing=surface_forcing, sponge=sponge,
            grid=grid, vertex_mask=vertex_mask, t_seconds=t_seconds,
            z_coord=z_coord, iwm_fields=iwm_fields, config=config)
    else:
        new_state = model._step_impl(
            state, dt, freshwater=freshwater,
            surface_forcing=surface_forcing, sponge=sponge,
            grid=grid, vertex_mask=vertex_mask, t_seconds=t_seconds,
            z_coord=z_coord, iwm_fields=iwm_fields, config=config)
    if (config or model.config).polar_filter.use_polar_filter:
        new_state = model._apply_polar_filter(
            new_state, dt, grid=grid, z_coord=z_coord, config=config)
    if model.config.freeze_floor:
        new_state = model._apply_freeze_floor(new_state)
    return new_state


def single_device_step(model):
    """The complete un-jitted step of ``model`` for a caller's own scan or jit.

    ``model._step_impl`` alone stops before the polar filter and the freezing floor, which
    ``model.step`` and the band step apply.  A scan must call this instead, so that one device and
    several give the same run.  Models without these two (MPAS) hand back ``_step_impl``.
    """
    if not hasattr(model, "_apply_polar_filter"):
        return model._step_impl
    return partial(ocean_step_body, model, grid=None, vertex_mask=None)


def build_band_grids(grid, n_devices: int):
    """Build the ``n_devices`` UNIFORM lat-band geometries for the SPMD step,
    reusing the tested MPI band slicers (no bespoke re-derivation).

    Requires ``grid.n_lat % n_devices == 0`` so every band has the same leading
    shape — a ``shard_map`` body is ONE program, so the per-band grids must be
    structurally identical (only the values + the north band's active fold
    differ). ``make_latlon_band_layout`` would otherwise hand the first
    ``n_lat % n_devices`` ranks one extra row.

    Returns a list of ``n_devices`` band-local ``LatLonCGridGeometry`` (rank 0 =
    south band ... rank ``n_devices-1`` = north band). The slicer keeps
    ``total_area`` GLOBAL on every band (area-weighted-mean denominator), slices
    v/q rows ``[s:e+1]`` (the shared staggered boundary face), and localizes the
    bipolar fold — active only on the north band, ``fold_j=cap_j=-1`` sentinel on
    interior bands so ``fold_is_local()`` is False there and the pad_ns_*
    operators fall through to the SPMD band halo. See omip-multinode-spmd-scope.

    ``latlon_mpi`` defers ``from mpi4py import MPI`` to function scope, so these
    pure slicers import without requiring mpi4py.
    """
    from legoesm.parallel.latlon_mpi import (
        make_latlon_band_layout,
        slice_cgrid_geometry_to_band,
    )
    n_lat = int(grid.n_lat)
    if n_devices < 1:
        raise ValueError(f"n_devices must be >= 1, got {n_devices}")
    if n_lat % n_devices != 0:
        raise ValueError(
            f"SPMD lat-band requires n_lat ({n_lat}) divisible by n_devices "
            f"({n_devices}) so every band is uniform (one shard_map program). "
            f"Pick n_devices among the divisors of {n_lat}.")
    fold = getattr(grid, "fold", None)
    return [
        slice_cgrid_geometry_to_band(
            grid,
            make_latlon_band_layout(r, n_devices, n_lat, int(grid.n_lon), fold))
        for r in range(n_devices)
    ]


def _build_band_vertex_masks(model, n_dev):
    """Per-band vertex masks (n_lat/N+1, n_lon+1): SLICE the model's primed GLOBAL
    vertex mask ``[s : e+1]`` per band (the v/q-row stagger ``slice_cgrid_geometry_
    to_band`` uses for ``area_q``).

    The slice — NOT a per-band ``compute_vertex_mask`` — is what makes the
    band-cut rows correct.  The global ``model._vertex_mask`` already encoded the
    four-cell product at EVERY vertex row including the interior cut rows (it saw
    the neighbour-band cells), so band ``r``'s vertex rows ``[r*nl : r*nl+nl+1]``
    are exact.  A per-band ``compute_vertex_mask`` would instead pad the band's
    cell mask with a POLE WALL at the cut (``pad_with_pole_bc_lat`` has no SPMD
    branch — it falls to the local constant pad), delivering a wrong (walled)
    north/south boundary vertex row at interior cuts — the "one row off at the
    cut" failure the ``compute_vertex_mask`` docstring warns about.

    Requires the model's vertex mask to be primed (``model._ensure_vertex_mask``
    on the concrete initial state; ``step`` does this on the first call).
    """
    vmask = model._vertex_mask
    if vmask is None:
        raise RuntimeError(
            "make_sharded_ocean_step: the model vertex-mask cache is not "
            "primed.  Call model._ensure_vertex_mask(state) (or model.step) "
            "on the concrete initial state before building the sharded step.")
    vmask = np.asarray(vmask)                   # (n_lat+1, n_lon+1)
    n_lat = vmask.shape[0] - 1
    nl = n_lat // n_dev
    # v/q-row stagger: band r owns global vertex rows [r*nl : r*nl+nl+1] (the
    # shared interior boundary vertex row appears in band r AND band r+1) — the
    # same [s:e+1] slice slice_cgrid_geometry_to_band applies to area_q.
    return [jnp.asarray(vmask[r * nl: r * nl + nl + 1]) for r in range(n_dev)]


# Ordered flag names for the ocean MESH+TREE gate used by the scatter/gather
# bridges and by the returned SPMD callable. STATIC tuple: fixed width.
_OCEAN_MESH_ENTRY_FLAGS = (
    "has_mesh", "n_dev", "n_axes", "axis_names", "axis_sizes",
    "has_tree", "tree_schema",
)


def _agree_ocean_mesh_entry(mesh, tree=None, *, where: str) -> None:
    """Agree the mesh AND a pytree LEAF SCHEMA before a scatter/gather.

    #1362 round 4, blockers 5-6.  Both directions are collective here: the
    gather's ``replicate_leaf`` compiles a jit identity with replicated
    ``out_shardings``, and the scatter's DIRECT ``device_put`` of a full
    global array onto a cross-process ``NamedSharding`` falls back to an
    all-gather (documented on ``latlon_spmd.shard_leaf``) -- so the earlier
    "SCATTER, therefore no collective" exemption was FALSE for this lane.
    One collective runs PER LEAF, so the leaf schedule (optional fields,
    dtypes, shapes) is rank-local data and is folded into one digest.
    """
    names, sizes = mesh_axis_terms(mesh)
    assert_flags_agree(_OCEAN_MESH_ENTRY_FLAGS, (
        float(mesh is not None),
        float(mesh.devices.size if mesh is not None else 0),
        float(len(names)),
        name_digest48(names),
        name_digest48(sizes),
        float(tree is not None),
        tree_schema_digest48(tree) if tree is not None else FLAG_ABSENT,
    ), context=where)


def shard_state_latlon(state, mesh):
    """Lay out a ``LatLonCGridOceanState`` for the lat-band SPMD step.

    Cell / u-grid array fields (leading dim ``n_lat``) shard ``P("lat")``.  The
    staggered ``v`` / ``v_mask`` (leading dim ``n_lat+1``) are carried as
    ``v_lower = field[0:n_lat]`` (``n_lat`` rows, ``P("lat")``) — the top pole row
    ``field[n_lat]`` is a 0 wall on the regular grid and is reconstructed in-body
    by the band halo.  ``None`` fields pass through.  The inverse is
    :func:`gather_state_latlon`.

    This is the layout the in-``shard_map`` body of :func:`make_sharded_ocean_step`
    expects; the test uses it instead of a uniform ``tree.map(P("lat"))`` (which
    fails on ``v`` because ``n_lat+1`` is not divisible by ``N``).
    """
    # FIRST statement: a DIRECT ``device_put`` of full global arrays onto a
    # cross-process ``NamedSharding`` is serviced by an ALL-GATHER, and one
    # runs per leaf -- so both the mesh and the leaf SCHEDULE are rank-local
    # inputs to a collective (#1362 round 4, blockers 5-6).
    _agree_ocean_mesh_entry(mesh, state, where="shard_state_latlon")
    # v-carrier contract (see make_sharded_ocean_step's fold note): the TOP
    # v-face row (regular pole wall OR tripole seam/cap row) must be
    # wall-masked — the carrier drops it and reconstructs it as zero, which
    # would silently delete a LIVE seam row.  Host-side check on the
    # concrete state (this fn runs outside jit).
    assert_pytree_bytes_equal(state, "shard_state_latlon")
    vm = getattr(state, "v_mask", None)
    if vm is not None:
        import numpy as _np

        if _np.asarray(vm.data)[-1].any():
            raise ValueError(
                "shard_state_latlon: the state's TOP v-face row is LIVE "
                "(v_mask[-1] has ocean faces) — the lat-band v-carrier "
                "drops that row and reconstructs it as the pole/cap wall "
                "zero, which would silently delete seam velocities. "
                "Mask the cap row (the tripole cap convention) or extend "
                "the carrier before sharding this state.")

    def _shard_cell(field):
        if field is None:
            return None
        sh = NamedSharding(mesh, _lat_spec(field.data))
        return field.replace(data=addressable_shard_put(field.data, sh))

    def _shard_v(field):
        if field is None:
            return None
        # Drop the TOP v-row (the north pole wall, v==0 on the regular grid) so
        # the leading dim becomes n_lat (divisible by N).  ROUND-TRIP INVARIANT
        # (codex finding): shard_state_latlon -> gather_state_latlon re-appends a
        # ZERO top row, so the round-trip is a bitwise identity ONLY when the
        # input's top v-row is already zero (a valid masked regular-grid state;
        # the pole-wall BC enforces v[n_lat]=0 every step).  An arbitrary nonzero
        # top row (e.g. a raw IC perturbation) is dropped -> reconstructed as 0:
        # CORRECT for the dynamics (the pole wall zeros it at step 1) but not a
        # bit round-trip of that one row.  NOT for a tripole north fold (raises
        # in make_sharded_ocean_step) where the top row is a live fold partner.
        nlat1 = field.data.shape[0]
        v_lower = field.data[:nlat1 - 1]           # drop the top pole-wall row
        sh = NamedSharding(mesh, _lat_spec(v_lower))
        return field.replace(data=addressable_shard_put(v_lower, sh))

    updates = {}
    for name in _V_STAGGERED_STATE_FIELDS:
        updates[name] = _shard_v(getattr(state, name))
    # Every other (array) leaf: shard P("lat").  NamedTuple fields not in the
    # v-staggered set and not None get the cell sharding; None stays None.
    for name in state._fields:
        if name in _V_STAGGERED_STATE_FIELDS:
            continue
        val = getattr(state, name)
        if val is None:
            updates[name] = None
        elif hasattr(val, "data"):                 # a Field
            updates[name] = _shard_cell(val)
        else:
            # Non-Field, non-None leaf (e.g. a raw array carry like psi).
            # Shard 2-D+ on lat, replicate lower-rank — matches shard_pytree.
            arr = jnp.asarray(val)
            spec = _lat_spec(arr) if arr.ndim >= 1 else P()
            # ndim>=1 lat-shards via _lat_spec (1-D included); only true
            # scalars replicate.
            updates[name] = addressable_shard_put(arr, NamedSharding(mesh, spec))
    return state._replace(**updates)


def shard_forcing_latlon(forcing, mesh):
    """Lay out a forcing pytree (``FreshwaterForcing`` / ``OceanSurfaceForcing``
    / ``SpongeForcing`` — or any nesting of them) for the lat-band SPMD step.

    Every OMIP forcing field is CELL-CENTERED ``(n_lat, n_lon[, nlev])`` (the
    cell->face wind-stress interpolation happens INSIDE the step through the
    SPMD-aware halo pads), so array leaves shard ``P("lat", None, ...)`` with
    no ``v_lower`` handling; scalars replicate; ``None`` fields pass through
    untouched (they vanish from the pytree structure, matching the specs the
    step derives).  ``forcing=None`` returns ``None``.
    """
    # FIRST statement: the `forcing is None or mesh is None` return below
    # SKIPS every per-leaf put, so a rank with no forcing would leave a peer
    # blocked in one (#1362 round 4, blocker 6).
    _agree_ocean_mesh_entry(mesh, forcing, where="shard_forcing_latlon")
    if forcing is None or mesh is None:
        return forcing
    assert_pytree_bytes_equal(forcing, "shard_forcing_latlon")

    def _put(leaf):
        if leaf is None:
            return None
        arr = jnp.asarray(leaf)
        return addressable_shard_put(arr, NamedSharding(mesh, _lat_spec(arr)))

    return jax.tree.map(_put, forcing)


def shard_forcing_stack_latlon(stack, mesh):
    """Lay out a STACKED per-block forcing pytree for the lat-band SPMD
    block-scan (the ``run_omip`` JRA55 lanes; see
    ``_build_jra55_block_fn`` / ``_build_jra55_block_fn_interp``).

    Unlike :func:`shard_forcing_latlon` (per-step, lat at axis 0), the
    block builders stack ``N`` steps / raw records along a LEADING axis,
    so the lat axis sits at position 1.  A ``(n_rec, n_lat, n_lon[, ...])``
    leaf therefore shards ``P(None, "lat", ...)`` (records replicated, the
    time index stays shard-local so the in-scan interpolation needs no
    cross-band comm); a bare ``(n_lat, n_lon)`` leaf shards ``P("lat", None)``;
    1-D metadata / scalars replicate; ``None`` and non-array leaves pass
    through.  ``mesh=None`` returns ``stack`` unchanged (serial lane).

    CONTRACT: rank is the ONLY signal used, so a rank-2 leaf is assumed to
    be a ``(n_lat, n_lon)`` field and is lat-sharded on axis 0.  Any future
    metadata that is genuinely rank-2 but NOT lat-major (e.g. a
    ``(n_rec, n_meta)`` table) would be silently mis-sharded — keep such
    metadata 1-D (or replicate it explicitly) before it reaches this helper.

    Keeping this next to :func:`shard_state_latlon` means the driver and
    the parity tests share ONE layout definition — the block-scan forcing
    stack must be laid out consistently with the state the sharded step
    carries, and a second copy would drift.
    """
    # FIRST statement: same rank-local early-return + per-leaf put as
    # shard_forcing_latlon (#1362 round 4, blocker 6).
    _agree_ocean_mesh_entry(mesh, stack,
                            where="shard_forcing_stack_latlon")
    if mesh is None:
        return stack

    assert_pytree_bytes_equal(stack, "shard_forcing_stack_latlon")

    def _put(leaf):
        if leaf is None or not hasattr(leaf, "ndim"):
            return leaf
        arr = jnp.asarray(leaf)
        if arr.ndim >= 3:
            spec = P(None, "lat", *((None,) * (arr.ndim - 2)))
        elif arr.ndim == 2:
            spec = P("lat", None)
        else:
            spec = P()
        return addressable_shard_put(arr, NamedSharding(mesh, spec))

    return jax.tree.map(_put, stack)


def append_vface_wall_row(v_lower):
    """Rebuild the full ``(n_lat+1, ...)`` staggered v-array from the lat-band
    carrier ``v_lower`` by appending the TOP wall row (zeros).

    This is THE reconstruction of the row the carrier drops: the regular-grid
    north pole wall / tripole cap row, identically zero under the v-carrier
    contract (:func:`shard_state_latlon` REFUSES a state whose top v-face row
    is live), so the result is bit-identical to the original staggered array.
    Shared by :func:`gather_state_latlon` (full-state gather) and the
    persistent-lane DEVICE-SIDE staggered reads (the OMIP driver's
    surface-current consumers, ``run_omip_core2._surface_uv_faces``) so the
    row reconstruction is written once.  Works on any trailing shape (3-D
    leaves or 2-D surface slices) and preserves sharding under GSPMD.
    """
    wall = jnp.zeros_like(v_lower[:1])
    return jnp.concatenate([v_lower, wall], axis=0)


def gather_state_latlon(state, mesh, *, to_host: bool = False):
    """Inverse of :func:`shard_state_latlon`: gather every leaf to a single device
    and rebuild the full ``(n_lat+1, ...)`` ``v`` / ``v_mask`` by appending the
    pole-wall row (zeros) the layout dropped.

    The appended row is the north pole wall (``v == 0`` there on the regular
    grid), which is exactly what the single-device rest/forced state carries, so
    the gathered state is bit-comparable to the single-device reference.

    Multi-controller (route-B ``jax.distributed``, mesh spanning processes):
    replication routes through a jit-compiled identity instead of
    ``device_put`` (see :func:`legoesm.parallel.latlon_spmd.replicate_leaf`,
    the primitive shared with the atm gather); the single-process path is
    byte-unchanged.
    """
    # FIRST statement (#1362 round 4). Two rank-local hazards live below:
    # ``replicate_leaf`` runs a real cross-process collective (a jit identity
    # with replicated out_shardings; XLA inserts the all-gather), and the
    # ``if ... is None: continue`` skips mean a state whose OPTIONAL fields
    # differ across processes performs a DIFFERENT NUMBER of those
    # collectives -- one rank finishing while a peer still waits. So agree the
    # mesh AND the ordered list of fields that will actually be gathered,
    # before the first one runs.
    _agree_ocean_mesh_entry(mesh, state, where="gather_state_latlon")
    from legoesm.parallel.latlon_spmd import replicate_leaf

    rep = NamedSharding(mesh, P())
    _mp = jax.process_count() > 1

    def _gather_arr(a):
        out = replicate_leaf(a, rep, multiprocess=_mp)
        if not to_host:
            return out
        # HOST-RESIDENT gather (the eORCA025 full-card memory fix): keeping
        # every gathered leaf REPLICATED on every device holds a whole extra
        # global state (~15-30 GB f64) resident per GPU, which is what pushed
        # the 8-band full card over 48 GB even after the step's own live
        # peak had scaled down to ~18 GiB (smoke 9474077).  Pull each leaf
        # to host numpy and FREE the device copy immediately, so only ONE
        # leaf (~1 GB) ever stages on the device at a time.  The host loop
        # consumes numpy anyway, and shard_state_latlon device_puts from
        # any backing on the way back in.  Collective count/order per rank
        # is UNCHANGED (one replicate per leaf) -- the multiprocess safety
        # contract above is untouched.
        host = np.asarray(out)
        try:
            out.delete()
        except Exception:               # pragma: no cover - non-deletable
            pass
        return host

    updates = {}
    for name in _V_STAGGERED_STATE_FIELDS:
        field = getattr(state, name)
        if field is None:
            updates[name] = None
            continue
        v_lower = _gather_arr(field.data)
        # north pole-wall / cap row (the shared reconstruction helper).
        # Under to_host the append runs in numpy so the result STAYS on the
        # host (jnp.concatenate would silently re-device-put the leaf).
        if to_host:
            wall = np.zeros((1,) + tuple(v_lower.shape[1:]),
                            dtype=v_lower.dtype)
            updates[name] = field.replace(
                data=np.concatenate([np.asarray(v_lower), wall], axis=0))
        else:
            updates[name] = field.replace(data=append_vface_wall_row(v_lower))
    for name in state._fields:
        if name in _V_STAGGERED_STATE_FIELDS:
            continue
        val = getattr(state, name)
        if val is None:
            updates[name] = None
        elif hasattr(val, "data"):
            updates[name] = val.replace(data=_gather_arr(val.data))
        else:
            updates[name] = _gather_arr(jnp.asarray(val))
    return state._replace(**updates)


def shard_cell_pytree_latlon(tree, mesh):
    """Lay out a pytree of CELL-centred fields (leading dim ``n_lat``) for the
    lat-band SPMD lane -- the prognostic sea-ice tile (``SeaIceState`` /
    ``DynamicSeaIceState``: every leaf is ``(n_lat, n_lon[, n_cat])``).

    Same layout as the cell fields of :func:`shard_state_latlon` (``P("lat")``
    on axis 0, scalars replicated) so the ice tile the OMIP block scan carries
    next to the ocean state is sharded consistently with it; ``None`` leaves
    pass through.  NO staggered (``n_lat+1``) field may be in ``tree`` -- the
    ice tile has none; a leading dim that is not the mesh's ``n_lat`` multiple
    raises inside ``addressable_shard_put`` rather than silently replicating.
    Inverse: :func:`gather_cell_pytree_latlon`.
    """
    _agree_ocean_mesh_entry(mesh, tree, where="shard_cell_pytree_latlon")
    assert_pytree_bytes_equal(tree, "shard_cell_pytree_latlon")

    def _put(leaf):
        if leaf is None or not hasattr(leaf, "ndim"):
            return leaf
        arr = jnp.asarray(leaf)
        spec = _lat_spec(arr) if arr.ndim >= 1 else P()
        return addressable_shard_put(arr, NamedSharding(mesh, spec))

    return jax.tree.map(_put, tree)


def gather_cell_pytree_latlon(tree, mesh, *, to_host: bool = False):
    """Inverse of :func:`shard_cell_pytree_latlon`: replicate every leaf to a
    single-device / host array (route-B safe via ``replicate_leaf``)."""
    _agree_ocean_mesh_entry(mesh, tree, where="gather_cell_pytree_latlon")
    from legoesm.parallel.latlon_spmd import replicate_leaf
    rep = NamedSharding(mesh, P())
    _mp = jax.process_count() > 1

    def _get(leaf):
        if leaf is None or not hasattr(leaf, "ndim"):
            return leaf
        out = replicate_leaf(leaf, rep, multiprocess=_mp)
        return np.asarray(out) if to_host else out

    return jax.tree.map(_get, tree)


# Ordered flag names for the ocean SPMD entry gate. STATIC tuple: the payload
# width is fixed by this literal, never by rank-local data.
_OCEAN_SPMD_ENTRY_FLAGS = (
    "has_mesh", "n_dev", "n_axes", "axis_names", "axis_sizes",
    "grid_n_lat", "grid_n_lon", "geom_schema", "fold_active",
    "config_digest", "has_vertex_mask", "n_steps", "donate_state",
)


def _agree_ocean_spmd_entry(
    model, mesh, *, where: str, n_steps=None, donate_state: bool = False
) -> None:
    """Agree every rank-local input, as the FIRST statement of a public factory.

    #1362 / codex round 2, ocean twin of the atmosphere's
    ``_agree_spmd_entry``.  This lane has the same shape of hazard: the
    ``mesh is None`` early return, ``build_band_grids``' divisibility
    validation, and ``_build_band_vertex_masks`` (which throws if only THIS
    rank lacks a primed vertex-mask cache) all execute BEFORE the schema
    collective.  Any of them lets one process raise or return while a peer
    blocks in ``process_allgather`` -- a HANG rather than an error.

    Agreeing the mesh shape, grid dimensions and fold state up front makes
    every downstream rank-local check symmetric by construction.

    ``axis_names`` carries the ORDERED axis-name digest, not just the axis
    COUNT: the band body indexes ``mesh.axis_names[0]``, so two processes
    whose meshes name that axis differently would psum/ppermute over
    different axes while every count-based flag agreed (the ocean instance of
    codex round-3 blocker 2, which was found on the atmosphere twin --
    fixing only the lane where a defect was reported is what left five
    unguarded paths after round 1).

    Grid dimensions go through :func:`coerce_count`, which NEVER raises, and
    the refusal is deferred until AFTER the collective; building a collective
    payload must not be able to kill one rank while its peers block in the
    gather (codex round-3 blocker 3, same rationale as the atm twin).
    """
    # Defensive attribute reads: nothing in the payload build may raise before
    # the collective (see the atm twin for the full rule).
    grid = getattr(model, "grid", None)
    fold = getattr(grid, "fold", None)
    names, sizes = mesh_axis_terms(mesh)
    problems = []

    def _count(value, label, absent=FLAG_ABSENT):
        payload, problem = coerce_count(value, absent=absent)
        if problem is not None:
            problems.append((label, problem))
        return payload

    flags = (
        float(mesh is not None),
        float(mesh.devices.size if mesh is not None else 0),
        float(len(names)),
        name_digest48(names),
        name_digest48(sizes),
        _count(getattr(grid, "n_lat", None), "grid.n_lat", absent=0.0),
        _count(getattr(grid, "n_lon", None), "grid.n_lon", absent=0.0),
        # The geometry array fields that `build_band_grids` slices and
        # `_replicated_put` broadcasts, by dtype + shape.
        tree_schema_digest48(grid),
        float(bool(fold is not None and getattr(fold, "is_active", False))),
        # ONE digest over EVERY static scalar of the ocean config instead of a
        # hand-picked few: the step body branches on `outer_integrator`, the
        # tracer integrator, the polar filter, the freeze floor and the EW
        # overlap, and NONE of them were agreed (codex round-4, blocker 3).
        # A valid/invalid or euler/ab2 split makes one rank raise during
        # tracing while its peer compiles a different program.
        config_digest48(getattr(model, "config", None)),
        # `_build_band_vertex_masks` RAISES when this cache is unprimed, and
        # it runs before the schema collective -- so its presence must be
        # agreed first or an unprimed rank dies while its peer blocks
        # (codex round-4, blocker 4).
        float(getattr(model, "_vertex_mask", None) is not None),
        _count(n_steps, "n_steps"),
        float(bool(donate_state)),
    )
    assert_flags_agree(_OCEAN_SPMD_ENTRY_FLAGS, flags, context=where)
    # AFTER the collective only: symmetric on every rank (see atm twin).
    for label, problem in problems:
        raise ValueError(f"{where}: {label} {problem}")


# Ordered flag names for the PER-INVOCATION gate on the returned ocean SPMD
# callable. STATIC tuple: fixed width, never rank-local.
_OCEAN_CALL_ENTRY_FLAGS = (
    "has_mesh", "n_dev", "axis_names", "axis_sizes",
    "state_schema", "has_forcing", "forcing_schema",
    "has_aux", "aux_schema",
)


def _agree_ocean_spmd_call(mesh, state, forcing, *, where: str,
                           aux=None) -> None:
    """Agree a returned ocean SPMD callable's per-CALL inputs, FIRST statement.

    #1362 round 4, blocker 7.  ``sharded_step`` runs ``_validate_forcing_layout``
    and builds a rank-local cache key BEFORE entering its ``shard_map``: a
    forcing layout that is invalid on one rank only makes that rank raise while
    its peers enter the collective program -- a hang.  The state + forcing leaf
    SCHEMA is agreed too, because ``in_specs``/``out_specs`` are derived from
    it, so two processes with different optional fields compile different
    programs.

    Cost: one small allgather per CALL, and an exact no-op under a single
    process.  See the atmosphere twin ``_agree_spmd_call`` for why gating only
    on cache misses is NOT a valid optimisation.
    """
    names, sizes = mesh_axis_terms(mesh)
    assert_flags_agree(_OCEAN_CALL_ENTRY_FLAGS, (
        float(mesh is not None),
        float(mesh.devices.size if mesh is not None else 0),
        name_digest48(names),
        name_digest48(sizes),
        tree_schema_digest48(state),
        float(forcing is not None),
        (tree_schema_digest48(forcing) if forcing is not None
         else FLAG_ABSENT),
        # aux (codex r20 item 2): a rank-local None-vs-provided or schema
        # mismatch must fail HERE, not desynchronize the jit call below.
        float(aux is not None),
        (tree_schema_digest48(aux) if aux is not None else FLAG_ABSENT),
    ), context=where)


def make_sharded_ocean_step(model, mesh, *, donate_state: bool = False):
    """Return ``step(state, dt, freshwater=None, surface_forcing=None,
    sponge=None, t_seconds=None) -> state`` running ``model.step``
    lat-band-SPMD.

    The forcing channels mirror ``model.step``'s keyword surface: pass
    pytrees laid out with :func:`shard_forcing_latlon` (cell-centered
    ``(n_lat, n_lon[, nlev])`` leaves shard on the lat axis; ``t_seconds``
    is a replicated scalar like ``dt``).  ``None`` forcing keeps the
    dynamics-only program; each distinct None<->populated combination
    compiles (and caches) its own executable.

    Parameters
    ----------
    model
        ``LatLonCGridOceanModel`` (latlon geometry; tripole north-fold is a
        follow-up — raises ``NotImplementedError`` if ``model.grid.fold`` is
        active).
    mesh
        A 1-D ``jax.sharding.Mesh`` with axis name ``"lat"`` (from
        ``legoesm.parallel.mesh.create_latlon_mesh(...).mesh``).

    Notes
    -----
    Build the ``N`` band geometries + band vertex masks host-side, stack their
    ARRAY fields into a replicated pytree, and index by
    ``jax.lax.axis_index("lat")`` in the ``shard_map`` body (the geometry SCALAR
    fields stay static — see the module docstring).  ``dt`` is a TRACED,
    replicated operand and the jitted ``shard_map`` is built once and cached
    (a per-call rebuild re-traced the whole ocean step every call — see the
    ``_cache`` note below).  ``check_vma=False`` (the JAX >= 0.8
    replication check) because the band halo intentionally reads neighbour-rank
    data (replication-unaware).

    The state must be laid out with :func:`shard_state_latlon` (``v`` /
    ``v_mask`` carried as the ``n_lat``-row ``v_lower``).  The body reconstructs
    each band's ``nl+1`` v-faces, runs the step on the band geometry, and
    converts the result back to the ``v_lower`` representation.

    ``donate_state=True`` (forward runs only) donates the input state
    buffers to the compiled call, so the caller must treat its input arrays as
    consumed (JAX may delete them). Never use it under ``jax.grad``/``vjp`` or when the
    caller keeps the input state, and the state must not share arrays with
    any other argument. A mesh-less (single-device) step is not a compiled
    program and refuses the flag.
    """
    # FIRST statement: agree every rank-local input before ANY
    # rank-local check can raise or return (codex round-2).
    _agree_ocean_spmd_entry(model, mesh, where="make_sharded_ocean_step")
    if mesh is None:                   # single-device: plain step
        if donate_state:
            raise ValueError(
                "make_sharded_ocean_step(donate_state=True) needs a mesh: the "
                "single-device step is not a compiled program, so there is no "
                "buffer to donate")
        return lambda state, dt, **forcing_kwargs: model.step(
            state, dt, **forcing_kwargs)

    n_dev = mesh.devices.size
    axis = mesh.axis_names[0]

    # Tripole north-fold (scaling-audit item 4): SUPPORTED under the same
    # v-carrier contract as the regular grid.  Every fold-touching operator
    # is already uniform-program fold-capable (the data-dependent
    # ``north_fold_mask``/``apply_north_fold`` selection on
    # ``axis_index == N-1`` — gated by test_latlon_spmd_northfold), and
    # ``build_band_grids``' slicer keeps ``is_active`` rank-consistent with
    # the ``fold_j=-1`` sentinel off the north band.  The one structural
    # assumption is the v-carrier's: the TOP v-face row (the seam/cap row,
    # ``v[n_lat]``) must be WALL-MASKED so the in-body reconstruction's
    # zero row is exact — true for the cap-row convention of
    # ``create_synthetic_tripole`` and the eORCA masks (``v_mask[-1] == 0``;
    # the serial step keeps ``v[-1] == 0`` identically).  That contract is
    # asserted on the CONCRETE state in :func:`shard_state_latlon` — a live
    # (unmasked) seam v-row refuses loudly there instead of silently
    # reconstructing zeros here.

    # --- host-side band geometries + vertex masks (replicated, indexed in-body) ---
    band_grids = build_band_grids(model.grid, n_dev)
    band_vmasks = _build_band_vertex_masks(model, n_dev)
    template = band_grids[0]           # static-scalar source (uniform bands)
    array_field_names = _geom_array_field_names(template)

    # Stack each geometry ARRAY field over the band axis (rank 0..N-1) and
    # SHARD along that axis (#1370 stage (iii), codex round-18): each device
    # holds ONLY its own band's slab instead of the whole global stack —
    # this was one of the residual ~1.4-1.7 global-field-equivalents of
    # per-device residency left after the host-side-build fix (probe
    # 26524423). The leading axis has length n_dev, so P("lat") divides it
    # exactly; the body indexes its local slab at [0]. Values are unchanged
    # — same stack, different placement; the process-0 broadcast +
    # divergence guard below runs on HOST values and is placement-blind.
    rep = NamedSharding(mesh, P("lat"))

    def _replicated_put(arr, name):
        # (Name kept for history; this is a SHARDED P("lat") stack put.)
        # checked_shard_put replaces the broadcast_checked+device_put pair:
        # the broadcast's psum program is [n_processes, stack] (nd x 849 MB
        # at LL2304 — the @96/@128 wall), and a numpy device_put onto an
        # all-process sharding pays jax's whole-array assert_equal on top.
        # The per-band gate keeps the divergence contract (n_bands is
        # schema-gated just below, so payload widths agree). ONE shared
        # implementation: legoesm.parallel.geometry_consistency.
        return checked_shard_put(
            arr, name, rep, context="make_sharded_ocean_step",
            n_bands=n_dev)

    # Schema gate FIRST (one fixed-shape collective every process reaches):
    # a process-dependent field list or a mixed jax_enable_x64 setting would
    # otherwise desynchronize the per-field gathers below instead of failing
    # with a clear message.
    # Build the raw stacks FIRST so the schema gate can also cover each
    # field's dtype class and ndim -- those decide the per-field payload
    # shape below, so a bool-vs-float disagreement must fail HERE rather than
    # deadlock in the per-field gather.
    _raw_geom = {
        name: jnp.stack([jnp.asarray(getattr(g, name)) for g in band_grids],
                        axis=0)
        for name in array_field_names
    }
    _raw_vmask = jnp.stack([jnp.asarray(m) for m in band_vmasks], axis=0)
    _gate_names = [*array_field_names, "vertex_mask"]
    assert_schema_agrees(
        _gate_names, n_dev, context="make_sharded_ocean_step",
        arrays=[*(_raw_geom[n] for n in array_field_names), _raw_vmask])

    geom_stacks = {name: _replicated_put(_raw_geom[name], name)
                   for name in array_field_names}
    vmask_stack = _replicated_put(_raw_vmask, "vertex_mask")

    # --- FULL-CARD band stacks: z-coord per-cell fields + iwm forcing maps ---
    # The body receives a band state and band geometry, but the model's
    # z_coord and _iwm_forcing were GLOBAL — a --partial-cell run died with
    # `mul (1208,1440,75) vs (302,1440,1)` in compute_frozen_geom_density
    # (eORCA025 4-GPU smoke, job 9472667).  Band them exactly like the
    # geometry: host-slice per band (slice_zcoord_to_band is the tested MPI
    # slicer), stack on a leading band axis, shard P("lat"), index [0]
    # in-body, and thread through ocean_step_body's z_coord=/iwm_fields=
    # overrides.  A z-star coordinate with no per-cell fields (and no iwm)
    # produces EMPTY stacks and a None override — bit-identical to before.
    from legoesm.parallel.latlon_mpi import (
        make_latlon_band_layout, slice_zcoord_to_band,
    )
    n_lat_g = int(model.grid.n_lat)
    nl_band = n_lat_g // n_dev
    _zc_global = model.z_coord
    zc_field_names = tuple(
        n for n in ("h_partial", "bottom_level", "is_active")
        if isinstance(getattr(_zc_global, n, None), (jax.Array, np.ndarray))
        and getattr(_zc_global, n).ndim >= 2
        and int(getattr(_zc_global, n).shape[0]) == n_lat_g)
    if zc_field_names:
        _band_layouts = [
            make_latlon_band_layout(r, n_dev, n_lat_g,
                                    int(model.grid.n_lon),
                                    getattr(model.grid, "fold", None))
            for r in range(n_dev)]
        _band_zcs = [slice_zcoord_to_band(_zc_global, lay)
                     for lay in _band_layouts]
        _raw_zc = {n: jnp.stack(
            [jnp.asarray(getattr(b, n)) for b in _band_zcs], axis=0)
            for n in zc_field_names}
    else:
        _raw_zc = {}
    _iwm_global = getattr(model, "_iwm_forcing", None)
    if _iwm_global is not None:
        def _stack_iwm_leaf(leaf):
            arr = jnp.asarray(leaf)
            if arr.ndim >= 2 and int(arr.shape[0]) == n_lat_g:
                return jnp.stack(
                    [arr[r * nl_band:(r + 1) * nl_band]
                     for r in range(n_dev)], axis=0)
            # scalars / profiles replicate: same value on every band row.
            return jnp.stack([arr] * n_dev, axis=0)
        _raw_iwm = jax.tree.map(_stack_iwm_leaf, _iwm_global)
    else:
        _raw_iwm = None
    # CONFIG per-cell array leaves (the runoff-depth ln_rnf_depth_ini map,
    # the A_h latitudinal profile, and any future config-carried map): the
    # config must stay a STATIC closure -- its Python floats/bools gate
    # trace-time branches, so it can never ride shard_map as data wholesale.
    # Band-stack ONLY its ARRAY leaves whose leading dim is the latitude
    # (n_lat rows -> [r*nl:(r+1)*nl]; n_lat+1 v-rows -> [s:e+1]); everything
    # else is reconstructed in-body from the static leaf values (the
    # geometry template._replace pattern applied to the whole config tree).
    # A_h_lat_profile is a hashable TUPLE (static-config / jit-cache-key
    # contract), so tree_flatten explodes it into scalar float leaves that the
    # array-leaf band-stacker below SKIPS -- the band body then keeps the
    # GLOBAL-length profile and raises `n_lat vs nl_band` on the eORCA025
    # full-card SPMD path (#1666).  Present the profile to the flatten AS AN
    # ARRAY (single lat-row leaf) so the generic stacker band-slices it exactly
    # like z_coord; the in-body config is a TRACED closure (it already carries
    # array slabs), so an array leaf there is consistent, and the outer static
    # model.config keeps its tuple untouched.
    #
    # SEAM CORRECTNESS (codex+GLM #1666, both P1): a band derives its v-face
    # profile from its LOCAL cell profile, which wall-copies the band edges and
    # so gets interior band SEAMS wrong by the full row-to-row Δprof (first
    # order; material for a sharp profile).  Fix: compute the EXACT global
    # v-face profile here (n_lat+1) and inject it as `A_h_lat_profile_v` -- the
    # generic stacker's `n_lat+1` branch slices it to each band's [s : e+1]
    # v-faces (correct neighbour-averaged seam values), and the consumer uses
    # it instead of deriving band-locally.
    _config_for_bands = model.config
    _lv_cfg = getattr(_config_for_bands, "lateral_viscosity", None)
    _prof_tuple = (getattr(_lv_cfg, "A_h_lat_profile", None)
                   if _lv_cfg is not None else None)
    if _prof_tuple is not None:
        _prof_u_arr = jnp.asarray(_prof_tuple)
        _prof_v_arr = jnp.concatenate([          # exact serial v-faces (n_lat+1)
            _prof_u_arr[:1],
            0.5 * (_prof_u_arr[:-1] + _prof_u_arr[1:]),
            _prof_u_arr[-1:]])
        _config_for_bands = _config_for_bands._replace(
            lateral_viscosity=_lv_cfg._replace(
                A_h_lat_profile=_prof_u_arr,
                A_h_lat_profile_v=_prof_v_arr))
    _cfg_leaves, _cfg_treedef = jax.tree_util.tree_flatten(_config_for_bands)
    _cfg_array_idx = []
    _raw_cfg = {}
    for _i, _leaf in enumerate(_cfg_leaves):
        if not isinstance(_leaf, (jax.Array, np.ndarray)):
            continue
        shp = tuple(_leaf.shape)
        if shp and shp[0] == n_lat_g:
            _raw_cfg[_i] = jnp.stack(
                [jnp.asarray(_leaf)[r * nl_band:(r + 1) * nl_band]
                 for r in range(n_dev)], axis=0)
            _cfg_array_idx.append(_i)
        elif shp and shp[0] == n_lat_g + 1:
            _raw_cfg[_i] = jnp.stack(
                [jnp.asarray(_leaf)[r * nl_band:(r + 1) * nl_band + 1]
                 for r in range(n_dev)], axis=0)
            _cfg_array_idx.append(_i)
    # Schema gate for the NEW stacks (same reason as the geometry gate: a
    # process-dependent field list must fail loudly, not desynchronize the
    # per-leaf collectives).  One fixed-shape collective every process
    # reaches, even when both stacks are empty.
    _iwm_leaves = ([] if _raw_iwm is None else
                   jax.tree_util.tree_flatten_with_path(_raw_iwm)[0])
    _aux_gate_names = [f"zc:{n}" for n in zc_field_names] + [
        f"iwm:{jax.tree_util.keystr(pth)}" for pth, _ in _iwm_leaves] + [
        f"cfg:{i}" for i in _cfg_array_idx]
    assert_schema_agrees(
        _aux_gate_names, n_dev, context="make_sharded_ocean_step.fullcard",
        arrays=[*(_raw_zc[n] for n in zc_field_names),
                *(leaf for _, leaf in _iwm_leaves),
                *(_raw_cfg[i] for i in _cfg_array_idx)])
    zc_stacks = {n: _replicated_put(_raw_zc[n], f"zc:{n}")
                 for n in zc_field_names}
    cfg_stacks = {i: _replicated_put(_raw_cfg[i], f"cfg:{i}")
                  for i in _cfg_array_idx}
    if _raw_iwm is not None:
        iwm_stacks = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(_raw_iwm),
            [_replicated_put(leaf, f"iwm:{jax.tree_util.keystr(pth)}")
             for pth, leaf in _iwm_leaves])
    else:
        iwm_stacks = None

    # Static perms for the v north-boundary-row ppermute (band r receives band
    # r+1's v_lower[0] = global v[e]; north band non-target receives 0).
    perm_north, _perm_south = latlon_band_perms(n_dev)

    def _body(state_local, forcing_local, geom_stacks_local,
              vmask_stack_local, zc_stacks_local, iwm_stacks_local,
              cfg_stacks_local, dt):
        fw_local, sf_local, sponge_local, t_s_local = forcing_local
        r = jax.lax.axis_index(axis)

        # Rebuild this band's geometry. The stacks are SHARDED P("lat") on
        # their leading band axis, so inside shard_map each device's local
        # view is its own (1, ...) slab — index [0], NOT [r] (stage (iii);
        # [r] was the replicated-stack indexing). Static scalars
        # (n_lat_local, n_lon, radius, dlon, dlat, fold) come from the band
        # template. The fold is inactive + identical on every band here.
        geom_arrays = {name: geom_stacks_local[name][0]
                       for name in array_field_names}
        band_geom = template._replace(**geom_arrays)
        band_vmask = vmask_stack_local[0]

        # Rebuild this band's z-coordinate + iwm forcing the same way: index
        # the local (1, ...) slab of each stacked per-cell field and overlay
        # it on the GLOBAL object, whose reference profiles / static scalars
        # are band-invariant.  Empty stacks (a z-star coordinate, no iwm)
        # give a None override — the model then reads its own globals, which
        # is only correct single-band, and multi-band configs without
        # per-cell fields never consult them per row anyway.
        band_zc = (model.z_coord._replace(
            **{n: zc_stacks_local[n][0] for n in zc_field_names})
            if zc_field_names else None)
        band_iwm = (jax.tree.map(lambda s_: s_[0], iwm_stacks_local)
                    if iwm_stacks_local is not None else None)
        if cfg_stacks_local:
            _leaves = list(_cfg_leaves)
            for _i, _slab in cfg_stacks_local.items():
                _leaves[_i] = _slab[0]
            band_cfg = jax.tree_util.tree_unflatten(_cfg_treedef, _leaves)
        else:
            band_cfg = None

        # Reconstruct the band's nl+1 v-faces from the nl-row v_lower.  band r's
        # north boundary row is band r+1's v_lower[0] (= global v[e]); the north
        # band (no r+1) receives the pole-wall 0 via the ppermute non-target.
        def _reconstruct_v(field):
            if field is None:
                return None
            v_lower = field.data                      # (nl, n_lon[, nlev])
            boundary = jax.lax.ppermute(
                v_lower[0:1], axis, perm_north)        # band r+1's first row -> 0 at top
            v_band = jnp.concatenate([v_lower, boundary], axis=0)  # nl+1 rows
            return field.replace(data=v_band)

        # Convert a returned nl+1 v back to the nl-row v_lower (drop the boundary
        # row, owned by band r+1).
        def _to_v_lower(field):
            if field is None:
                return None
            return field.replace(data=field.data[:-1])

        # Fused v-carrier reconstruction (scaling-M4): under the SAME
        # trace-time switch as the pad aggregation, pack the boundary-row
        # ppermutes of ALL staggered carriers (v + v_mask) into one
        # collective per dtype group — value-identical (a bit-copy
        # exchange; the flag flip re-keys the sharded_step cache below so
        # a reused step object rebuilds).  Default ON -- receipt for THIS
        # lane: ocean LL2304@128, job 26692291, fused -4.9 % (A/A2 off-arm
        # drift 0.06 %); see halo_latlon.py for the full contract note.
        # Set LEGOESM_LATLON_SPMD_FUSED_HALO=0 for the historical
        # per-field ppermutes (byte-identical, just more collectives).
        import os as _os
        _fused_v = _os.environ.get(
            "LEGOESM_LATLON_SPMD_FUSED_HALO", "1") != "0"
        present = [name for name in _V_STAGGERED_STATE_FIELDS
                   if getattr(state_local, name) is not None]
        if _fused_v and len(present) > 1:
            fulls = reconstruct_vface_lower_multi(
                tuple(getattr(state_local, n).data for n in present),
                axis, perm_north)
            v_updates = {n: getattr(state_local, n).replace(data=f)
                         for n, f in zip(present, fulls)}
            for name in _V_STAGGERED_STATE_FIELDS:
                v_updates.setdefault(name, None)
        else:
            v_updates = {name: _reconstruct_v(getattr(state_local, name))
                         for name in _V_STAGGERED_STATE_FIELDS}
        state_band = state_local._replace(**v_updates)

        result = ocean_step_body(model, state_band, dt,
                            grid=band_geom, vertex_mask=band_vmask,
                            freshwater=fw_local, surface_forcing=sf_local,
                            sponge=sponge_local, t_seconds=t_s_local,
                            z_coord=band_zc, iwm_fields=band_iwm,
                            config=band_cfg)

        out_updates = {name: _to_v_lower(getattr(result, name))
                       for name in _V_STAGGERED_STATE_FIELDS}
        return result._replace(**out_updates)

    # Build the JITTED shard_map ONCE and cache it — the atm sibling's fix
    # (make_sharded_atm_latlon_step, probe 8561202): a bare shard_map is NOT
    # compilation-cached, so rebuilding it per call re-traced + recompiled the
    # (large, un-jitted) ocean band step EVERY call (~80 s/step at 16x32x3 nd=4
    # on CPU — host tracing, not compute; the bench's scaling number was
    # meaningless). ``dt`` is a TRACED operand (was a mutated closure cell,
    # which also forced the per-call rebuild) so a changing dt does not
    # retrigger compilation.
    _cache = {}
    n_lat_global = int(model.grid.n_lat)

    def _validate_forcing_layout(forcing):
        """Loudly refuse forcing leaves the lat-band shard cannot split.

        Every OMIP forcing field is CELL-CENTERED ``(n_lat, n_lon[, nlev])``
        — there are no v-face ``(n_lat+1, …)`` forcing arrays, so no
        ``v_lower`` handling.  A wrong-leading-dim leaf would otherwise die
        inside shard_map with an opaque divisibility error.
        """
        leaves, _ = jax.tree_util.tree_flatten_with_path(forcing)
        for path, leaf in leaves:
            nd = int(getattr(leaf, "ndim", np.ndim(leaf)))
            if nd == 1:
                # No OMIP forcing field is 1-D; _lat_spec would shard a
                # profile/staggered vector over "lat" silently-wrong
                # (codex r1 #2).
                raise ValueError(
                    f"sharded ocean step: forcing leaf "
                    f"{jax.tree_util.keystr(path)} is 1-D "
                    f"(shape {tuple(leaf.shape)}); forcing must be "
                    f"cell-centered (n_lat, n_lon[, nlev]) arrays or "
                    f"scalars.")
            if nd >= 2 and int(leaf.shape[0]) != n_lat_global:
                raise ValueError(
                    f"sharded ocean step: forcing leaf {jax.tree_util.keystr(path)} "
                    f"has leading dim {leaf.shape[0]} != n_lat "
                    f"({n_lat_global}); forcing must be cell-centered "
                    f"(n_lat, n_lon[, nlev]) to shard on the lat axis.")

    def sharded_step(state, dt, freshwater=None, surface_forcing=None,
                     sponge=None, t_seconds=None, aux=None):
        # ``aux``: the sharded geometry+vmask stacks. When this wrapper runs
        # INSIDE an outer trace (a bench/driver jit/scan — jit-of-jit
        # inlines the inner call), concrete closure arrays become
        # OUTER-trace constants whose value the MLIR handler cannot fetch
        # for non-addressable arrays (broken since #1370-iii sharded the
        # stacks). Outer-jit callers MUST thread ``step.aux`` through their
        # jit boundary as an ARGUMENT and pass it back here.
        # ONE forcing operand: None fields drop out of the pytree structure,
        # so specs derived by tree.map skip them automatically and the
        # structure key below distinguishes every None<->array combination.
        _agree_ocean_spmd_call(
            mesh, state, (freshwater, surface_forcing, sponge, t_seconds),
            where="make_sharded_ocean_step.step", aux=aux)
        # ``dt`` is traced below, where the model's own check is silent.
        model._check_coriolis_dt(model.config, dt)
        # store_mass_flux (#1442, codex RED 3): ``out_specs=in_spec`` is derived
        # from the INPUT state, so a step that ADDS mass_flux_u/v leaves has no
        # spec for them.  Seed them here -- BEFORE ``in_spec`` -- through the
        # model's own shared seeder, which sizes them off state.u/state.v and so
        # produces the ``v_lower`` (n_lat) shape this carrier already holds.
        # No-op when the flag is off or the slots are already seeded, so the
        # cache key and the historical path are unchanged.
        # Rank-uniform: keyed off the STATIC config bool, not rank-local data,
        # so every rank seeds identically (no structure divergence across the
        # collectives below).
        from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
            seed_mass_flux_carry,
            seed_salt_flux_carry,
        )
        state = seed_mass_flux_carry(
            state, getattr(model.config, "store_mass_flux", False))
        state = seed_salt_flux_carry(
            state, getattr(model.config, "store_salt_flux", False))
        forcing = (freshwater, surface_forcing, sponge, t_seconds)
        _validate_forcing_layout((freshwater, surface_forcing, sponge))
        # Cache key = the state's AND forcing's pytree STRUCTURE, plus the
        # forcing leaves' RANKS: in_specs/out_specs are derived from them,
        # so a later call with a different structure (an optional field
        # flipping None <-> Field, a sea-ice lane populating sf.salt_flux,
        # the restoring lane passing no forcing at all) OR a same-field
        # rank change (SpongeForcing.gamma is legitimately 2-D horizontal
        # OR 3-D full-rank — same structure, different _lat_spec; codex r1
        # #1) must rebuild the shard_map rather than reuse stale specs.
        forcing_ndims = tuple(
            int(getattr(leaf, "ndim", np.ndim(leaf)))
            for leaf in jax.tree.leaves(forcing))
        # The SPMD fused-halo switch is read at TRACE time inside the pad
        # dispatch — flipping LEGOESM_LATLON_SPMD_FUSED_HALO on a reused
        # step object must rebuild the shard_map, not reuse a stale jaxpr
        # (codex, audit item 7).
        import os as _os

        # Default ON (job 26692291, ocean LL2304@128 fused -4.9 %); the
        # cache key below still carries the resolved value, so flipping the
        # env var mid-process rebuilds rather than reusing a stale jaxpr.
        _fused_halo = _os.environ.get(
            "LEGOESM_LATLON_SPMD_FUSED_HALO", "1") != "0"
        key = (jax.tree.structure(state), jax.tree.structure(forcing),
               forcing_ndims, _fused_halo)
        fn = _cache.get(key)
        if fn is None:
            in_spec = jax.tree.map(_lat_spec, state)
            # Forcing leaves are cell-centered -> plain lat-band specs;
            # scalars (t_seconds) replicate, exactly like dt.
            forcing_spec = jax.tree.map(_lat_spec, forcing)
            # Stage (iii): the stacks are banded on their leading axis, so
            # the shard_map spec matches their P("lat") placement (the body
            # indexes its local (1, ...) slab at [0]).
            geom_spec = jax.tree.map(lambda _x: P("lat"), geom_stacks)
            vmask_spec = P("lat")
            zc_spec = jax.tree.map(lambda _x: P("lat"), zc_stacks)
            cfg_spec = jax.tree.map(lambda _x: P("lat"), cfg_stacks)
            iwm_spec = (jax.tree.map(lambda _x: P("lat"), iwm_stacks)
                        if iwm_stacks is not None else None)
            # JAX >= 0.8 top-level shard_map takes ``check_vma`` (the
            # replication check); the band halo reads neighbour-rank data so
            # disable it (same as the validated PCG / halo-parity shard_maps).
            fn = jax.jit(
                shard_map(
                    _body,
                    mesh=mesh,
                    in_specs=(in_spec, forcing_spec, geom_spec, vmask_spec,
                              zc_spec, iwm_spec, cfg_spec, P()),
                    out_specs=in_spec,
                    check_vma=False,
                ),
                donate_argnums=(0,) if donate_state else (),
            )
            _cache[key] = fn
        # Arm the SPMD halo backend ONLY around the call, then RESTORE the
        # previous backend (codex finding): leaving it globally armed makes a
        # later serial/full-domain ocean call take SPMD-only branches
        # (axis_index / ppermute / psum in pad_with_pole_bc_lat, conservation,
        # eta_floor) OUTSIDE a shard_map -> crash. The FIRST call traces with
        # the backend armed (baking the SPMD halo/reduction ops into the
        # compiled program); later calls reuse the cached compile, and the
        # arm/restore keeps any interleaved serial path untouched.
        # Save+restore the FULL backend state (backend + MPI topology + SPMD
        # mesh) so a prior "mpi"/"spmd" backend is restored intact: activate_*
        # clears the MPI topology, and set_halo_backend("mpi") REQUIRES a
        # topology (codex).
        from legoesm.grids.halo import (
            get_halo_backend, get_mpi_topology, get_spmd_mesh,
            set_halo_backend, set_spmd_mesh,
        )
        _prev_backend = get_halo_backend()
        _prev_topo = get_mpi_topology()
        _prev_mesh = get_spmd_mesh()
        activate_latlon_spmd_halo(mesh)
        try:
            _geom, _vmask, _zcS, _iwmS, _cfgS = (
                aux if aux is not None
                else (geom_stacks, vmask_stack, zc_stacks, iwm_stacks,
                      cfg_stacks))
            return fn(state, forcing, _geom, _vmask, _zcS, _iwmS, _cfgS,
                      jnp.asarray(dt))
        finally:
            set_spmd_mesh(_prev_mesh)
            set_halo_backend(_prev_backend, _prev_topo)

    # Expose the stacks, band body, and forcing validator so outer-jit / segment
    # callers can reuse them without duplicating geometry setup.
    sharded_step.aux = (geom_stacks, vmask_stack, zc_stacks, iwm_stacks,
                        cfg_stacks)
    sharded_step._band_body = _body
    sharded_step._validate_forcing_layout = _validate_forcing_layout
    return sharded_step


def make_sharded_ocean_segment(
    model,
    mesh,
    n_steps: int,
    *,
    donate_state: bool = False,
):
    """Return ``segment(state, dt, surface_forcing=None, freshwater=None, sponge=None, t_seconds=None) -> (state, all_finite)``
    advancing ``n_steps`` lat-band-SPMD ocean steps in ONE compiled ``jax.jit(shard_map(lax.scan))``.

    - Handles ``mesh is None`` via a single-device compiled serial segment.
    - Agrees on ``(model, mesh, n_steps)`` across multi-host processes before
      rank-local validation.
    - Seeds ``store_mass_flux`` / ``store_salt_flux`` carries and unrolls to the
      carry dtype fixed point before entering ``lax.scan``.
    - Advances ``t_seconds + i * dt`` on substep ``i`` so time-varying forcing
      (e.g. equilibrium tides) never freezes across the segment.
    - Checks ``T``, ``S``, ``eta``, ``u``, and ``v`` for finiteness across all
      shards once per segment.
    """
    # Multi-host agreement BEFORE any rank-local validation/branching
    _agree_ocean_spmd_entry(
        model, mesh, where="make_sharded_ocean_segment",
        n_steps=n_steps, donate_state=donate_state,
    )

    from legoesm.grids.halo import (
        get_halo_backend,
        get_mpi_topology,
        get_spmd_mesh,
        set_halo_backend,
        set_spmd_mesh,
    )
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        seed_mass_flux_carry,
        seed_salt_flux_carry,
    )
    from legoesm.parallel.shard_map_compat import shard_map

    n_s = int(n_steps)
    if n_s < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps!r}")

    def _require_tide_clock(t_seconds):
        # Same fail-fast as ``model.step``: an enabled tide with no clock
        # would otherwise be silently inert for the whole segment.
        _tf = getattr(model.config, "tidal_forcing", None)
        if _tf is not None and _tf.enabled and t_seconds is None:
            raise ValueError(
                "tidal_forcing.enabled=True but the ocean segment was called "
                "without t_seconds; pass the elapsed model time so the "
                "equilibrium tide is applied."
            )

    def _state_local_finite(st_loc):
        return (
            jnp.all(jnp.isfinite(st_loc.T.data))
            & jnp.all(jnp.isfinite(st_loc.S.data))
            & jnp.all(jnp.isfinite(st_loc.eta.data))
            & jnp.all(jnp.isfinite(st_loc.u.data))
            & jnp.all(jnp.isfinite(st_loc.v.data))
        )

    def _unroll_to_stable_carry(step_with_idx, st_in, total_steps):
        """Unroll leading steps until carry pytree + leaf dtypes reach a fixed point."""
        st = st_in
        idx = 0
        while idx < total_steps:
            st_next = step_with_idx(st, jnp.asarray(idx, dtype=jnp.int32))
            idx += 1
            same_struct = jax.tree.structure(st_next) == jax.tree.structure(st)
            same_dtypes = same_struct and all(
                jnp.result_type(a) == jnp.result_type(b)
                for a, b in zip(jax.tree.leaves(st_next), jax.tree.leaves(st))
            )
            st = st_next
            if same_dtypes:
                break
        return st, idx

    # Standard single-device fallback when create_latlon_mesh() returns None
    if mesh is None:
        _serial_cache: dict = {}

        def _serial_body(state_in, forcing_in, dt_in):
            fw_in, sf_in, sp_in, t0_in = forcing_in

            def _one(st, i_step):
                t_i = None if t0_in is None else (t0_in + i_step.astype(dt_in.dtype) * dt_in)
                return ocean_step_body(
                    model, st, dt_in, grid=None, vertex_mask=None,
                    freshwater=fw_in, surface_forcing=sf_in,
                    sponge=sp_in, t_seconds=t_i,
                )

            st_cur, done = _unroll_to_stable_carry(_one, state_in, n_s)
            if done < n_s:
                rem_idx = jnp.arange(done, n_s, dtype=jnp.int32)
                st_cur, _ = jax.lax.scan(
                    lambda s, i_s: (_one(s, i_s), None), st_cur, rem_idx
                )
            return st_cur, _state_local_finite(st_cur)

        def serial_segment(
            state,
            dt,
            surface_forcing=None,
            freshwater=None,
            sponge=None,
            t_seconds=None,
            *,
            aux=None,
        ):
            _require_tide_clock(t_seconds)
            model._check_coriolis_dt(model.config, dt)
            state = seed_mass_flux_carry(
                state, getattr(model.config, "store_mass_flux", False)
            )
            state = seed_salt_flux_carry(
                state, getattr(model.config, "store_salt_flux", False)
            )
            forcing = (freshwater, surface_forcing, sponge, t_seconds)
            key = (jax.tree.structure(state), jax.tree.structure(forcing))
            fn = _serial_cache.get(key)
            if fn is None:
                fn = jax.jit(
                    _serial_body,
                    donate_argnums=(0,) if donate_state else (),
                )
                _serial_cache[key] = fn
            return fn(state, forcing, jnp.asarray(dt))

        serial_segment.aux = None
        serial_segment.n_steps = n_s
        serial_segment.donate_state = bool(donate_state)
        return serial_segment

    base = make_sharded_ocean_step(model, mesh, donate_state=False)
    band_body = base._band_body
    validate_forcing_layout = base._validate_forcing_layout
    geom_stacks, vmask_stack, zc_stacks, iwm_stacks, cfg_stacks = base.aux
    axis = mesh.axis_names[0]
    _cache: dict = {}

    def _seg_body(state_local, forcing_local, geom_s, vmask_s, zc_s, iwm_s, cfg_s, dt):
        fw_l, sf_l, sp_l, t0_l = forcing_local

        def _one_band(st, i_step):
            t_i = None if t0_l is None else (t0_l + i_step.astype(dt.dtype) * dt)
            return band_body(
                st, (fw_l, sf_l, sp_l, t_i), geom_s, vmask_s, zc_s, iwm_s, cfg_s, dt
            )

        out_local, done = _unroll_to_stable_carry(_one_band, state_local, n_s)
        if done < n_s:
            rem_idx = jnp.arange(done, n_s, dtype=jnp.int32)
            out_local, _ = jax.lax.scan(
                lambda st, i_s: (_one_band(st, i_s), None),
                out_local,
                rem_idx,
            )
        local_ok = _state_local_finite(out_local)
        all_ok = (
            jax.lax.pmin(jnp.where(local_ok, jnp.int32(1), jnp.int32(0)), axis) > 0
        )
        return out_local, all_ok

    def segment(
        state,
        dt,
        surface_forcing=None,
        freshwater=None,
        sponge=None,
        t_seconds=None,
        *,
        aux=None,
    ):
        _agree_ocean_spmd_call(
            mesh, state, (freshwater, surface_forcing, sponge, t_seconds),
            where="make_sharded_ocean_segment.segment", aux=aux,
        )
        forcing = (freshwater, surface_forcing, sponge, t_seconds)
        # After the multi-host agreement, so every rank raises together.
        _require_tide_clock(t_seconds)
        model._check_coriolis_dt(model.config, dt)
        state = seed_mass_flux_carry(
            state, getattr(model.config, "store_mass_flux", False)
        )
        state = seed_salt_flux_carry(
            state, getattr(model.config, "store_salt_flux", False)
        )
        validate_forcing_layout((freshwater, surface_forcing, sponge))
        forcing_ndims = tuple(
            getattr(x, "ndim", -1) for x in jax.tree.leaves(forcing)
        )
        import os as _os
        _fused_halo = _os.environ.get(
            "LEGOESM_LATLON_SPMD_FUSED_HALO", "1"
        ) != "0"
        key = (
            jax.tree.structure(state),
            jax.tree.structure(forcing),
            forcing_ndims,
            _fused_halo,
        )
        fn = _cache.get(key)
        if fn is None:
            in_spec = jax.tree.map(_lat_spec, state)
            forcing_spec = jax.tree.map(_lat_spec, forcing)
            geom_spec = jax.tree.map(lambda _x: P("lat"), geom_stacks)
            vmask_spec = P("lat")
            zc_spec = jax.tree.map(lambda _x: P("lat"), zc_stacks)
            cfg_spec = jax.tree.map(lambda _x: P("lat"), cfg_stacks)
            iwm_spec = (
                jax.tree.map(lambda _x: P("lat"), iwm_stacks)
                if iwm_stacks is not None
                else None
            )
            fn = jax.jit(
                shard_map(
                    _seg_body,
                    mesh=mesh,
                    in_specs=(
                        in_spec,
                        forcing_spec,
                        geom_spec,
                        vmask_spec,
                        zc_spec,
                        iwm_spec,
                        cfg_spec,
                        P(),
                    ),
                    out_specs=(in_spec, P()),
                    check_vma=False,
                ),
                donate_argnums=(0,) if donate_state else (),
            )
            _cache[key] = fn

        _prev_backend = get_halo_backend()
        _prev_topo = get_mpi_topology()
        _prev_mesh = get_spmd_mesh()
        activate_latlon_spmd_halo(mesh)
        try:
            _geom, _vmask, _zcS, _iwmS, _cfgS = (
                aux
                if aux is not None
                else (geom_stacks, vmask_stack, zc_stacks, iwm_stacks, cfg_stacks)
            )
            return fn(
                state, forcing, _geom, _vmask, _zcS, _iwmS, _cfgS, jnp.asarray(dt)
            )
        finally:
            set_spmd_mesh(_prev_mesh)
            set_halo_backend(_prev_backend, _prev_topo)

    segment.aux = base.aux
    segment.n_steps = n_s
    segment.donate_state = bool(donate_state)
    return segment


def make_sharded_ocean_step_global(model, mesh):
    """Return ``step(state_global, dt, surface_forcing=None, freshwater=None)``
    that takes a GLOBAL (single-device-layout) state + forcing and returns a
    GLOBAL state — the minimal-diff driver entry point.

    Wraps :func:`make_sharded_ocean_step`: shards the global state + forcing IN
    (:func:`shard_state_latlon` + :func:`shard_forcing_latlon`), runs the lat-band
    SPMD step, then gathers the state OUT (:func:`gather_state_latlon`).  This lets
    the OMIP host loop keep operating on a normal full-domain state — the per-step
    host BCs (SSS restore, prognostic ice, geothermal, BBL, nudge) see the
    gathered global state UNCHANGED — at the cost of a per-step gather/scatter
    (acceptable for the host-coupled OMIP driver; the pure-dynamics inner loop
    should use :func:`make_sharded_ocean_step` directly to stay sharded).

    ``mesh is None`` ⇒ the plain single-device ``model.step`` (no scatter/gather).
    """
    # FIRST statement: agree every rank-local input before ANY
    # rank-local check can raise or return (codex round-2).
    _agree_ocean_spmd_entry(model, mesh, where="make_sharded_ocean_step_global")
    if mesh is None:                   # single-device: plain step
        return lambda state, dt, surface_forcing=None, freshwater=None: (
            model.step(state, dt, freshwater=freshwater,
                       surface_forcing=surface_forcing))

    inner = make_sharded_ocean_step(model, mesh)

    def sharded_step_global(state, dt, surface_forcing=None, freshwater=None):
        _agree_ocean_spmd_call(mesh, state, (surface_forcing, freshwater),
                               where="make_sharded_ocean_step_global.step")
        # Scatter the global state AND forcing to the band layout
        # explicitly (the old comment claimed inner sharded the forcing;
        # it forwarded it global and relied on implicit JIT input
        # placement — jax's whole-array device_put assert under
        # multicontroller, the nd-linear wall this module removes).
        ss = shard_state_latlon(state, mesh)
        ss = inner(ss, dt,
                   surface_forcing=shard_forcing_latlon(surface_forcing, mesh),
                   freshwater=shard_forcing_latlon(freshwater, mesh))
        return gather_state_latlon(ss, mesh, to_host=True)

    return sharded_step_global
