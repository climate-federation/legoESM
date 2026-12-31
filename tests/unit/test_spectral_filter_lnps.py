"""The post-step spectral filter must not damp surface pressure by default.

Filtering ``lnps`` every step while the static orography ``phis_hat`` keeps
full truncation sharpness destroys the terrain-locked p_s structure that
hydrostatic balance requires: measured on T63L8, 36 steps of the 0.01
filter turned a 213 Pa fixed p_s offset into 1108 Pa (land-concentrated,
physics-independent) — the dominant term of the AIMIP dycore arms' WB2 mass
error. Standard spectral NWP applies horizontal diffusion to vor/div/T only.

The SFNO emulator must be told which form it uses
(``SFNOPrimitiveEquationConfig.filter_lnps``): the decks of the networks
trained under the legacy behaviour keep it.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    apply_spectral_filter_to_state,
    compute_spectral_filter,
)
from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def grid():
    return create_gaussian_grid(8, dealiasing="quadratic")


@pytest.fixture(scope="module")
def state(grid):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        isothermal_rest_state_spectral,
    )
    from legoesm.grids.vertical import create_sigma_coordinate

    sigma = create_sigma_coordinate(4)
    s = isothermal_rest_state_spectral(grid, sigma)
    # Small-scale-rich lnps so the filter has something to bite into.
    lam = np.asarray(grid.lon)[None, :]
    phi = np.asarray(grid.lat)[:, None]
    lnps = np.log(1.0e5 * (1.0 + 0.03 * np.cos(5 * lam) * np.cos(phi) ** 2))
    return s._replace(
        lnps_hat=s.lnps_hat.replace(data=sh_analysis(grid, jnp.asarray(lnps))),
        T_hat=s.T_hat.replace(
            data=s.T_hat.data
            + 1e-3 * sh_analysis(grid, jnp.asarray(lnps))[:, None]),
    )


@pytest.fixture(scope="module")
def spectral_filter(grid):
    return compute_spectral_filter(grid.ls, grid.n_max, order=4,
                                   cutoff_fraction=0.01)


def test_default_leaves_lnps_untouched(state, spectral_filter):
    out = apply_spectral_filter_to_state(state, spectral_filter)
    np.testing.assert_array_equal(np.asarray(out.lnps_hat.data),
                                  np.asarray(state.lnps_hat.data))


def test_default_still_filters_vor_div_T(state, spectral_filter):
    out = apply_spectral_filter_to_state(state, spectral_filter)
    # Non-vacuous: T carries small-scale power, so the filter must change it.
    assert not np.array_equal(np.asarray(out.T_hat.data),
                              np.asarray(state.T_hat.data))


def test_optin_filters_lnps(state, spectral_filter):
    out = apply_spectral_filter_to_state(state, spectral_filter,
                                         filter_lnps=True)
    assert not np.array_equal(np.asarray(out.lnps_hat.data),
                              np.asarray(state.lnps_hat.data))


def _emulator(grid, **cfg):
    from legoesm.atmosphere.dynamics.neural.sfno_pe import (
        SFNOPrimitiveEquationConfig, SFNOPrimitiveEquationModel)
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.ml.sfno import SFNOConfig

    return SFNOPrimitiveEquationModel(
        grid=grid, sigma_coord=create_sigma_coordinate(4),
        config=SFNOPrimitiveEquationConfig(
            sfno_config=SFNOConfig(in_channels=18, out_channels=18,
                                   embed_dim=8, n_blocks=1),
            correct_mass=False, spectral_filter_strength=0.01, **cfg),
        key=jax.random.PRNGKey(0))


@pytest.mark.parametrize("filter_lnps", [False, True])
def test_emulator_step_filters_lnps_only_when_told(grid, state, filter_lnps):
    """What the step does after the network, with the filter on."""
    m = _emulator(grid, filter_lnps=filter_lnps)
    out = m._apply_postprocess(state, state)
    assert not np.array_equal(np.asarray(out.T_hat.data),
                              np.asarray(state.T_hat.data))
    same = np.array_equal(np.asarray(out.lnps_hat.data),
                          np.asarray(state.lnps_hat.data))
    assert same is not filter_lnps


@pytest.mark.parametrize("bad", [{}, {"filter_lnps": None}, {"filter_lnps": "no"}])
def test_emulator_refuses_an_unstated_choice(grid, bad):
    with pytest.raises(ValueError, match="filter_lnps must be"):
        _emulator(grid, **bad)


def test_decks_of_trained_emulators_keep_the_form_they_were_trained_with():
    from pathlib import Path

    import yaml

    root = Path(__file__).parents[2] / "config"
    aimip = sorted((root / "aimip").rglob("variant_sfno_full.yaml"))
    assert len(aimip) == 4
    for p in aimip:
        assert yaml.safe_load(p.read_text())["sfno_filter_lnps"] is True, p
    wb = root / "wb" / "campaign"
    for name in ("spectral_t63_sfno_full", "spectral_t63_sfno_full_flux"):
        blk = yaml.safe_load((wb / f"{name}.yaml").read_text())["sfno_full"]
        assert (blk["filter_lnps"], blk["predicts"]) == (True, "state"), name


def test_change_deck_differs_from_the_campaign_deck_in_the_stated_rows():
    from pathlib import Path

    import yaml

    wb = Path(__file__).parents[2] / "config" / "wb" / "campaign"
    old, new = (yaml.safe_load((wb / f"{n}.yaml").read_text()) for n in (
        "spectral_t63_sfno_full", "spectral_t63_sfno_full_change"))
    assert new.pop("sfno_full") == {**old.pop("sfno_full"),
                                    "filter_lnps": False, "predicts": "change"}
    assert {k for k in old if new.get(k) != old[k]} == {"lr"}
    assert new["lr"] == 3.0e-4 and set(new) == set(old)
