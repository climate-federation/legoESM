"""Options without a latitude halo exchange refuse a split latitude axis."""
import ast
import inspect
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.grids import operators_latlon_cgrid
from legoesm.grids.halo import get_halo_backend, set_halo_backend
from legoesm.grids.latlon import create_latlon_grid, ensure_geometry
from legoesm.grids.halo_latlon import refuse_split_latitude
from legoesm.ocean import vertical
from legoesm.ocean.dynamics import (
    barotropic_latlon_cgrid, latlon_cgrid_operators, ocean_model_latlon_cgrid,
    ocean_pe_latlon_cgrid,
)
from legoesm.ocean.physics import bbl_adv
from legoesm.ocean.physics.lateral_mixing import gm_redi_latlon_cgrid
from legoesm.parallel.latlon_mpi import make_latlon_band_layout
from legoesm.parallel.latlon_spmd import activate_latlon_spmd_halo, deactivate_latlon_spmd_halo


@pytest.fixture
def band():
    """Arm the MPI band backend for one rank of ``n`` without an MPI launch."""
    assert get_halo_backend() == "local"
    yield lambda rank, n: set_halo_backend(
        "mpi", make_latlon_band_layout(rank, n, 12, 24))
    set_halo_backend("local")


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_every_band_refuses(band, rank):
    band(rank, 3)
    with pytest.raises(NotImplementedError, match="this option has no latitude halo"):
        refuse_split_latitude("this option")


def test_one_block_is_accepted(band):
    refuse_split_latitude("this option")
    band(0, 1)
    refuse_split_latitude("this option")


@pytest.mark.parametrize("n_lat, n_lon, refused", [(1, 2, False), (2, 1, True)])
def test_spmd_mesh(n_lat, n_lon, refused):
    """The activator the ocean step uses; only the names and sizes of the axes
    are read, so a stand-in mesh needs no second device."""
    activate_latlon_spmd_halo(SimpleNamespace(
        axis_names=("lat", "lon"), shape={"lat": n_lat, "lon": n_lon}))
    try:
        if refused:
            with pytest.raises(NotImplementedError):
                refuse_split_latitude("this option")
        else:
            refuse_split_latitude("this option")
    finally:
        deactivate_latlon_spmd_halo()


def test_nemo_sco_pressure_gradient_refuses_a_band_and_runs_on_one_block(band):
    grid = ensure_geometry(create_latlon_grid(12, 24))
    e3w = jnp.full((12, 24, 4), 100.0)
    depth = jnp.broadcast_to(50.0 + 100.0 * jnp.arange(4), e3w.shape)
    rhd = -1.0e-3 * jnp.cos(jnp.asarray(grid.lat))[:, None, None] * jnp.ones_like(e3w)

    def run():
        return latlon_cgrid_operators.nemo_hpg_sco_literal_cgrid(rhd, e3w, depth, grid, 10.0)

    assert np.isfinite(run()[1]).all()
    band(0, 2)
    with pytest.raises(NotImplementedError, match="nemo_sco"):
        run()


@pytest.mark.parametrize("module, name", [
    (latlon_cgrid_operators, "flux_divergence_viscosity_cgrid"),
    (latlon_cgrid_operators, "nemo_hpg_sco_literal_cgrid"),
    (latlon_cgrid_operators, "pv_flux_al81_partial_cell"),
    (latlon_cgrid_operators, "_om4_mom6_tendency"),
    (barotropic_latlon_cgrid, "_nemo_literal_een_coefficients"),
    (vertical, "nemo_qco_live_face_geometry_from_operands"),
    (gm_redi_latlon_cgrid, "compute_nemo_native_slopes"),
    (gm_redi_latlon_cgrid, "nemo_iso_face_masks"),
    (gm_redi_latlon_cgrid, "nemo_kappa_gm_to_faces"),
    (gm_redi_latlon_cgrid, "nemo_eiv_bolus_transport"),
    (gm_redi_latlon_cgrid, "nemo_iso_w_kappa_sums"),
    (gm_redi_latlon_cgrid, "nemo_iso_a33"),
    (gm_redi_latlon_cgrid, "nemo_iso_lap_tracer_tendency_latlon_cgrid"),
    (operators_latlon_cgrid, "north_neighbor_T"),
    (bbl_adv, "nemo_bbl_diffusive_geometry"),
    (bbl_adv, "bbl_static_geometry"),
    (bbl_adv, "nemo_bbl_static_geometry"),
    (ocean_pe_latlon_cgrid, "_een_fold_image_v_row"),
    (ocean_model_latlon_cgrid, "_coriolis_pair_operator"),
])
def test_operator_calls_the_refusal(band, module, name):
    """Called on a band, each operator stops before it touches its operands."""
    func = getattr(module, name)
    args = {k: None for k, p in inspect.signature(func).parameters.items()
            if p.default is p.empty and p.kind is not p.VAR_KEYWORD}
    if name == "_een_fold_image_v_row":
        args["enabled"] = True
    if name == "pv_flux_al81_partial_cell":
        args["north_fold_grid"] = object()
    if name == "_om4_mom6_tendency":
        args["nu2_sponge_h"] = object()
    band(0, 2)
    with pytest.raises(NotImplementedError, match="no latitude halo exchange"):
        func(**args)


def test_tke_live_face_metric_calls_the_refusal():
    """The one inline user, a branch of the model step: checked in the source."""
    tree = ast.parse(inspect.getsource(ocean_model_latlon_cgrid))
    for block in ast.walk(tree):
        body = getattr(block, "body", None)
        names = [getattr(n, "name", None) for n in body] if isinstance(body, list) else []
        if "_qco_r3" in names:
            before = body[names.index("_qco_r3") - 1]
            assert before.value.func.id == "refuse_split_latitude"
            return
    pytest.fail("the live-face branch (_qco_r3) is gone: update this test")
