"""The moist-oracle deck checkers, which decide whether a certification
number means anything.

``full_step_oracle_parity.py --moist`` reports a residual against a real
Fortran run.  Two preconditions make that number attributable: the
oracle deck's physics must not have touched the state, and the deck must
actually be moist.  Both are read out of the deck's own ``input.nml``,
so a parser slip does not raise -- it silently blesses the wrong deck
and manufactures a confident wrong certification.

Those functions previously had NO tests (GLM MINOR, job 9442724), and
one claim about them was only half-demonstrated: the dry deck is refused
by ``check_moist_deck`` on ``adiabatic``, which never exercised
``check_physics_is_inert``'s firing path at all.  Every case below is
synthetic so each checker's REFUSE path is reached on its own.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

_SRC = (pathlib.Path(__file__).resolve().parents[2]
        / "scripts/validate/fv3_native/full_step_oracle_parity.py")


def _mod():
    spec = importlib.util.spec_from_file_location("_fsop", _SRC)
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except SystemExit:          # argparse at import time, if any
        pass
    return m


M = _mod()

_CLEAN = """
 &fv_core_nml
   fv_sg_adj = -1
   consv_te = 0.0
   adiabatic = .false.
 /
"""


def _deck(tmp_path, text):
    d = tmp_path / "run"
    d.mkdir()
    (d / "input.nml").write_text(text)
    return str(d)


# ---------------------------------------------------------------- parser
def test_last_assignment_wins_not_first():
    """These decks carry a commented alternative and then the live
    value; taking the first match reads the wrong one."""
    t = "fv_sg_adj = -1\nfv_sg_adj = 1\n"
    assert M._nml_int(t, "fv_sg_adj") == 1
    t = "do_Held_Suarez = .false.\ndo_Held_Suarez = .true.\n"
    assert M._nml_logical(t, "do_held_suarez") is True
    t = "consv_te = 0.0\nconsv_te = 2.5\n"
    assert M._nml_real(t, "consv_te") == 2.5


def test_commented_assignments_are_ignored():
    """``!`` starts a comment. A first-match regex would read the
    commented-out safe value and miss the live one."""
    assert M._nml_real("!consv_te = 0.0\nconsv_te = 1.5\n",
                       "consv_te") == 1.5
    assert M._nml_int("  ! fv_sg_adj = -1\n  fv_sg_adj = 3\n",
                      "fv_sg_adj") == 3
    assert M._nml_logical("!adiabatic = .true.\nadiabatic = .false.\n",
                          "adiabatic") is False


def test_absent_keys_are_none_not_a_default():
    """A missing key must be distinguishable from a present one: the
    checkers refuse on None rather than assuming the safe value."""
    assert M._nml_int("", "fv_sg_adj") is None
    assert M._nml_real("", "consv_te") is None
    assert M._nml_logical("", "adiabatic") is None


def test_fortran_d_exponent_is_read_as_a_real():
    assert M._nml_real("consv_te = 1.0d0\n", "consv_te") == 1.0


# ------------------------------------------------- check_physics_is_inert
@pytest.mark.parametrize("switch", sorted(M._PHYSICS_SWITCHES))
def test_every_listed_physics_switch_refuses(tmp_path, switch):
    """Each switch clears ``no_tendency`` (fv_phys.F90) and so lets
    ``fv_update_phys`` write the state. One case per switch, so the
    list cannot rot to a subset that is actually enforced."""
    d = _deck(tmp_path, _CLEAN + f"\n {switch} = .true.\n")
    with pytest.raises(SystemExit, match=switch):
        M.check_physics_is_inert(d)


def test_subgrid_z_refuses(tmp_path):
    d = _deck(tmp_path, "consv_te = 0.\nadiabatic = .false.\n"
                        "fv_sg_adj = 1\n")
    with pytest.raises(SystemExit, match="fv_sg_adj"):
        M.check_physics_is_inert(d)


def test_unset_fv_sg_adj_refuses_rather_than_defaulting(tmp_path):
    d = _deck(tmp_path, "consv_te = 0.\nadiabatic = .false.\n")
    with pytest.raises(SystemExit, match="fv_sg_adj"):
        M.check_physics_is_inert(d)


def test_a_clean_deck_passes_physics(tmp_path):
    """ANTI-VACUITY: the refusals above must not be a checker that
    refuses everything."""
    M.check_physics_is_inert(_deck(tmp_path, _CLEAN))


# ----------------------------------------------------- check_moist_deck
def test_a_dry_deck_is_refused(tmp_path):
    """``zvir`` is nowhere in the namelist -- atmosphere.F90:156-161
    derives it from ``adiabatic``. A deck resolving ``.true.`` ran DRY,
    and scoring the moist port against it would measure the coupling
    itself as the error."""
    d = _deck(tmp_path, "fv_sg_adj = -1\nconsv_te = 0.\n"
                        "adiabatic = .true.\n")
    with pytest.raises(SystemExit, match="adiabatic"):
        M.check_moist_deck(d)


def test_a_deck_without_adiabatic_at_all_is_refused(tmp_path):
    d = _deck(tmp_path, "fv_sg_adj = -1\nconsv_te = 0.\n")
    with pytest.raises(SystemExit, match="adiabatic"):
        M.check_moist_deck(d)


@pytest.mark.parametrize("te", ["1.0", "-0.5", "1.0d0"])
def test_a_nonzero_consv_te_is_refused(tmp_path, te):
    d = _deck(tmp_path, f"fv_sg_adj = -1\nadiabatic = .false.\n"
                        f"consv_te = {te}\n")
    with pytest.raises(SystemExit, match="consv_te"):
        M.check_moist_deck(d)


def test_a_clean_moist_deck_passes(tmp_path):
    M.check_moist_deck(_deck(tmp_path, _CLEAN))


# ------------------------------------------------- the REAL pinned decks
def test_the_pinned_decks_classify_as_the_campaign_claims():
    """The two checkers on the actual oracle runs: the moist decks pass
    both, and the DRY deck is refused as moist. Skipped rather than
    failed off-cluster, since the pinned tree is a machine path."""
    root = pathlib.Path(M.ORACLE_ROOT)
    if not root.exists():
        pytest.skip(f"pinned oracle tree not present at {root}")
    for name in ("run_hydro_1step_moist_gfs",
                 "run_hydro_zerostep_moist_gfs"):
        M.check_physics_is_inert(str(root / name))
        M.check_moist_deck(str(root / name))
    dry = str(root / "run_hydro_1step_gfs")
    M.check_physics_is_inert(dry)          # the dry deck IS physics-free
    with pytest.raises(SystemExit, match="adiabatic"):
        M.check_moist_deck(dry)


# ------------------------------------------------------ the --use-cond arm
def _ucdeck(tmp_path, name, nml, prov):
    d = tmp_path / name
    d.mkdir()
    (d / "input.nml").write_text(nml)
    (d / "PROVENANCE").write_text(prov)
    return str(d)


_UC_PROV = "defines -DSPMD -Duse_netCDF -DUSE_COND -DMOIST_CAPPA\n"


def test_use_cond_deck_needs_the_defines_and_nwat4(tmp_path):
    ok = _ucdeck(tmp_path, "ok", _CLEAN + " nwat = 4\n", _UC_PROV)
    M.check_use_cond_deck(ok)
    for name, nml, prov, msg in (
            ("nocond", _CLEAN + " nwat = 4\n",
             "defines -DSPMD -DMOIST_CAPPA\n", "USE_COND"),
            ("noprov", _CLEAN + " nwat = 4\n", "", "no defines"),
            ("nwat6", _CLEAN + " nwat = 6\n", _UC_PROV, "nwat=6")):
        with pytest.raises(SystemExit, match=msg):
            M.check_use_cond_deck(_ucdeck(tmp_path, name, nml, prov))


@pytest.mark.parametrize("adiabatic, expect", [(".true.", 0.0),
                                               (".false.", 0.6)])
def test_use_cond_ic_zvir_follows_the_restart_source(tmp_path, adiabatic,
                                                      expect):
    """The IC deck is warm-started; its pt is the restart deck's, so the
    port IC is moist iff THAT deck was (looked up beside the IC by name,
    whatever cluster path PROVENANCE recorded)."""
    _ucdeck(tmp_path, "zs", f" adiabatic = {adiabatic}\n", "")
    ic = _ucdeck(tmp_path, "ic", _CLEAN,
                 "restart_from /elsewhere/fv3_oracle_pinned/zs\n")
    assert M.use_cond_ic_zvir(ic, 0.6) == expect


@pytest.mark.parametrize("argv, msg", [
    (["--use-cond"], "--backend jax --moist --tracers --tracer2 modulated"),
    (["--use-cond", "--backend", "jax", "--moist", "--tracers",
      "--tracer2", "modulated", "--consv", "1"], "one-step"),
])
def test_use_cond_cli_refusals(argv, msg):
    with pytest.raises(SystemExit, match=msg):
        M.main(argv)


def test_jax_adapter_pads_the_water_species(monkeypatch):
    """--use-cond: the lane gets cond_nwat tracers (the deck's two plus a
    zero rainwat) and use_cond/p_floor_width as passed; only the deck's
    own tracers are written back."""
    import numpy as np
    import legoesm.core.fv3_dynamics as jdyn
    import legoesm.core.fv3_cgrid_phase_3d as cg
    import legoesm.core.fv3_duo_stepper as ds
    seen = {}

    def fake_step(jctx, jstate, jpress, q, batched, **kw):
        seen.update(kw, nq=len(q), last=np.asarray(q[-1]))
        return {"state": {}, "press": {}, "q": [x + 1.0 for x in q],
                "pt_units": "K"}

    monkeypatch.setattr(ds, "build_jax_duo_stepper_context", lambda c: None)
    monkeypatch.setattr(cg, "state_3d_to_jax", lambda s: s)
    monkeypatch.setattr(jdyn, "fv_dynamics_step", fake_step)
    step = M._make_jax_step(ctx=None)
    a = np.zeros((2, 3))
    press = [{nm: a.copy() for nm in ("ps", "pe", "peln", "pk", "pkz")}
             for _ in range(6)]
    q = [[a + 1.0, a + 2.0] for _ in range(6)]
    step(None, [{} for _ in range(6)], press, q=q,
         use_cond=True, cond_nwat=3, p_floor_width=0.0)
    assert seen["nq"] == 3 and not seen["last"].any()
    assert (seen["use_cond"], seen["cond_nwat"], seen["p_floor_width"]) == (
        True, 3, 0.0)
    assert len(q[0]) == 2 and (q[0][0] == 2.0).all() and (q[0][1] == 3.0).all()


def test_use_cond_twin_must_differ_in_liq_wat_alone():
    import numpy as np
    a = np.ones((2, 3))
    ic = [{"sphum": a, "liq_wat": a, "rainwat": 0 * a} for _ in range(6)]
    ok = [{"sphum": a.copy(), "liq_wat": 0 * a, "rainwat": 0 * a}
          for _ in range(6)]
    M.check_use_cond_twin_tracers("twin", ok, ic)
    for nm, val, msg in (("liq_wat", a, "liq_wat"), ("rainwat", a, "rainwat"),
                         ("sphum", 2 * a, "sphum differs")):
        bad = [dict(f) for f in ok]
        bad[3] = {**bad[3], nm: val}
        with pytest.raises(SystemExit, match=msg):
            M.check_use_cond_twin_tracers("twin", bad, ic)


def test_jax_adapter_jit_path_keys_and_passes_use_cond(monkeypatch):
    """--jit: use_cond/cond_nwat/p_floor_width reach the compiled
    factory as static kwargs, and a use_cond step does not reuse the
    program compiled without it."""
    import numpy as np
    import legoesm.core.fv3_dynamics as jdyn
    import legoesm.core.fv3_cgrid_phase_3d as cg
    import legoesm.core.fv3_duo_stepper as ds
    built = []

    def fake_factory(jctx, km, batched, **kw):
        built.append(kw)
        return lambda st, pr, q, **dyn: {"state": {}, "press": {}, "q": q}

    monkeypatch.setattr(ds, "build_jax_duo_stepper_context", lambda c: None)
    monkeypatch.setattr(cg, "state_3d_to_jax", lambda s: s)
    monkeypatch.setattr(jdyn, "make_fv_dynamics_step_jit", fake_factory)
    step = M._make_jax_step(ctx=None, jit=True)
    a = np.zeros((2, 3))

    def call(**kw):
        press = [{nm: a.copy() for nm in ("ps", "pe", "peln", "pk", "pkz")}
                 for _ in range(6)]
        step(None, [{} for _ in range(6)], press, km=5,
             q=[[a.copy(), a.copy()] for _ in range(6)], **kw)

    call()
    call(use_cond=True, cond_nwat=3, p_floor_width=0.0)
    call(use_cond=True, cond_nwat=3, p_floor_width=0.0)
    assert len(built) == 2
    assert "use_cond" not in built[0]
    assert (built[1]["use_cond"], built[1]["cond_nwat"],
            built[1]["p_floor_width"]) == (True, 3, 0.0)


def test_use_cond_twin_must_be_the_same_build(tmp_path):
    prov = ("exe_sha256 abc\nsource_deck /p/run_nh_1step_gfs\n"
            "restart_from /p/run_nh_zerostep_moist_gfs\n" + _UC_PROV)
    step = _ucdeck(tmp_path, "step", _CLEAN, prov)
    M.check_use_cond_twin_matches(step, _ucdeck(tmp_path, "twin", _CLEAN, prov))
    for key, val in (("exe_sha256", "def"), ("restart_from", "/p/other"),
                     ("source_deck", "/p/other")):
        bad = "\n".join(f"{key} {val}" if ln.startswith(key) else ln
                        for ln in prov.splitlines()) + "\n"
        with pytest.raises(SystemExit, match=key):
            M.check_use_cond_twin_matches(
                step, _ucdeck(tmp_path, f"tw_{key}", _CLEAN, bad))


def test_use_cond_refuses_the_numpy_substep_trace():
    with pytest.raises(SystemExit, match="trace-substeps"):
        M.main(["--use-cond", "--backend", "jax", "--moist", "--tracers",
                "--tracer2", "modulated", "--trace-substeps"])


def test_use_cond_twin_must_integrate_the_same_step_and_span(tmp_path):
    prov = ("exe_sha256 abc\nsource_deck /p/s\nrestart_from /p/r\n" + _UC_PROV)
    nml = _CLEAN + " dt_atmos = 1920\n minutes = 32\n"
    step = _ucdeck(tmp_path, "step", nml, prov)
    M.check_use_cond_twin_matches(step, _ucdeck(tmp_path, "twin", nml, prov))
    for key, new in (("dt_atmos", " dt_atmos = 960\n minutes = 32\n"),
                     ("minutes", " dt_atmos = 1920\n minutes = 64\n"),
                     ("missing", " minutes = 32\n"),
                     ("hydro", " dt_atmos = 1920\n minutes = 32\n"
                               " hydrostatic = .false.\n")):
        with pytest.raises(SystemExit, match="input.nml differs"):
            M.check_use_cond_twin_matches(
                step, _ucdeck(tmp_path, f"tw_{key}", _CLEAN + new, prov))
