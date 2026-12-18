"""Smoke test for scripts/plot/plot_mpas_ice_tile_law_1320.py (#1320)."""
import runpy
from pathlib import Path

import numpy as np

_SCRIPT = (Path(__file__).resolve().parents[2]
           / "scripts/plot/plot_mpas_ice_tile_law_1320.py")


def test_plot_runs_and_the_two_laws_differ(tmp_path):
    main = runpy.run_path(str(_SCRIPT))["main"]
    out = tmp_path / "ice_tile_law.png"
    T, res = main(str(out), n_sweep=2)
    assert out.stat().st_size > 0 and len(T) == 2
    for law in ("ocean", "tiled", "ice_most"):
        assert np.isfinite(res[law][0]).all() and np.isfinite(res[law][1]).all()
    assert not np.allclose(res["ocean"][0], res["tiled"][0], rtol=1e-6)

    assert not np.allclose(res["ice_most"][0], res["tiled"][0], rtol=1e-6)


def test_checkpoint_probe_uses_saved_skin_and_refuses_wrong_order(tmp_path, monkeypatch):
    import json
    import jax.numpy as jnp
    import pytest
    from legoesm import constants
    from legoesm.forcing import amip
    from legoesm.grids import topography
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    module = runpy.run_path(str(_SCRIPT))
    mesh = create_grid("mpas", resolution=1)
    nc, ne, nl = mesh.nCells, mesh.nEdges, 8
    sigma = create_sigma_coordinate(nl, sigma_top=0.05, dtype=jnp.float64)
    fields = dict(T=np.full((nc, nl), 260.0), u=np.zeros((ne, nl)),
        p_s=np.full(nc, constants.p_ref), phis=np.zeros(nc),
        trc_q_v=np.full((nc, nl), 0.0015), trc_q_c=np.zeros((nc, nl)),
        ice_T_skin=np.full(nc, 250.0), day=np.array(30.0),
        physstate_col_index=np.arange(nc),
        meta_vgrid=np.stack([np.zeros(nl + 1), np.asarray(sigma.sigma_half)]))
    path = tmp_path / "checkpoint_day_0030.npz"
    np.savez(path, **fields)
    exp = dict(grid=dict(grid_type="mpas", resolution=1), dataset="custom",
        forcing_path="synthetic", sic_path="synthetic", sst_var="sst", sic_var="sic",
        time_var="time", lat_var="lat", lon_var="lon", sst_offset=0.0,
        sic_scale=1.0, T_ice=constants.T_freeze_ocean, start_year=1979,
        days=60, land_mask_path="synthetic")
    (tmp_path / "experiment_config.json").write_text(json.dumps(exp))
    forcing = amip.AMIPForcing(jnp.array([0.0, 60.0]),
        jnp.full((2, nc), 280.0), jnp.full((2, nc), 0.5), amip.AMIPForcingConfig())
    monkeypatch.setattr(amip, "load_amip_forcing", lambda *a, **k: forcing)
    monkeypatch.setattr(topography, "load_land_fraction", lambda *a: jnp.zeros(nc))
    out = tmp_path / "checkpoint.png"
    means = module["checkpoint_main"](path, out)
    assert out.stat().st_size > 0
    assert set(means) == {"ocean", "tiled", "ice_most"}
    assert means["ice_most"][0] != means["tiled"][0]
    saved = np.load(out.with_suffix(".npz"))
    np.testing.assert_array_equal(saved["ice_skin_K"], fields["ice_T_skin"])
    assert json.loads(out.with_suffix(".json").read_text())["n_ice"] == nc
    fields["physstate_col_index"] = np.arange(nc)[::-1]
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="global mesh order"):
        module["checkpoint_main"](path, out)
