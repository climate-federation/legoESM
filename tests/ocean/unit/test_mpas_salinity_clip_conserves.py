"""The MPAS step's salinity >= 0 clip must not add salt (RULE 0, #2994)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
from legoesm.ocean.init_mpas import rest_state_mpas_ocean
from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")


@pytest.fixture
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


@pytest.mark.parametrize("s_top", [35.0, -1e-3])
def test_step_keeps_salt_when_the_clip_acts(fp64_policy, s_top):
    mesh = create_voronoi_mesh(subdivision_level=2)
    z = create_ocean_z_star(n_levels=5, H_max=500.0, dz_surface=20.0, dz_deep=200.0)
    st = rest_state_mpas_ocean(mesh, z, S_uniform=35.0, H_max=500.0, land_lat_threshold=90.0)
    st = st._replace(S=st.S.replace(data=st.S.data.at[::7, 0].set(s_top)))
    cfg = MPASOceanConfig(n_barotropic_substeps=5, use_conservation_fixer=False)

    def salt(s):
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z,
                                    min_water_column_m=cfg.min_water_column_m)
        return float(jnp.sum(mesh.areaCell[:, None] * s.land_mask.data[:, None]
                             * h * s.S.data))

    new = MPASOceanModel(mesh, z, cfg).step(st, 60.0)
    assert new.S.data.dtype == jnp.float64
    assert float(new.S.data.min()) >= 0.0
    np.testing.assert_allclose(salt(new), salt(st), rtol=1e-13)
