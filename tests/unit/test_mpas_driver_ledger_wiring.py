"""Driver wiring of the MPAS budget ledger (#1311) — tripwire tests.

The functional behaviour is pinned at the two layers below the driver:
``test_mpas_physics_ledger`` (per-scheme rows close against the applied
physics) and ``test_mpas_step_ledger`` (full step ledger closes per column).
A full ``_run_column`` e2e needs forcing assets and is not a unit test, so the
driver layer gets SOURCE tripwires — each names the symbol that RUNS
(``ModelDriver._run_column``, the method the production chain calls) and each
fails if its forward/read/write is deleted (verified by construction: the
asserted strings exist only in the added wiring).
"""
import inspect

import pytest


@pytest.fixture(scope="module")
def run_mpas_src():
    from legoesm.driver.model_driver import ModelDriver

    return inspect.getsource(ModelDriver._run_column)


def test_physics_factory_receives_the_ledger_flag(run_mpas_src):
    """Full and held-radiation builds share the same ledger-aware factory."""
    import ast
    import textwrap

    tree = ast.parse(textwrap.dedent(run_mpas_src))
    factory, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                and n.name == "_build_physics")
    call, = (st.value for st in factory.body if isinstance(st, ast.Return))
    assert ast.unparse(call.func) == "make_physics"
    kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
    assert kwargs["budget_ledger"] == "_budget_ledger_on"
    assert kwargs["need_rad"] == "need_rad"
    builds = {ast.unparse(st.targets[0]): st.value for st in tree.body[0].body
              if isinstance(st, ast.Assign)}
    assert ast.unparse(builds["physics_fn"]) == "_build_physics(phys_cfg)"
    norad = builds["physics_fn_norad"]
    assert ast.unparse(norad.test) == "_subcycle_rad"
    assert ast.unparse(norad.body) == "_build_physics(phys_cfg, need_rad=False)"


def test_step_ledger_side_channel_is_read(run_mpas_src):
    assert '_step_ledger' in run_mpas_src, (
        "_run_column no longer reads model._step_ledger — accumulation is dead")


def test_percolumn_file_is_written_with_its_own_name(run_mpas_src):
    """The MPAS per-column schema must never share the FV global-row
    filename (budget_ledger.npz) — a consumer reading one schema must not
    silently get the other."""
    assert "budget_ledger_columns.npz" in run_mpas_src
    assert 'np.savez' in run_mpas_src
