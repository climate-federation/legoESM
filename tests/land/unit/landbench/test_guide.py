"""docs/landbench/README.md says what the scorers do: variables, units, targets, groups, years, files."""
import inspect
import json
import pathlib
import re
import sys

import pytest

REPO = pathlib.Path(__file__).parents[4]
sys.path.insert(0, str(REPO / "scripts/validate/landbench"))
import score_grid as sg  # noqa: E402
import score_towers as st  # noqa: E402

TEXT = (REPO / "docs/landbench/README.md").read_text()


def table(name) -> list[list[str]]:
    rows = re.search(rf"<!-- {name} -->\n(.*?)\n<!-- end -->", TEXT, re.S).group(1).splitlines()[2:]
    return [[c.strip().replace("`", "") for c in r.strip("|").split("|")] for r in rows]


def test_tower_variables():
    rows = table("towers")
    assert {v: u for v, u, _ in rows} == st.UNITS and len(rows) == len(st.UNITS)
    assert {g: tuple(v for v, _, h in rows if h == g) for g in st.VARIABLE_GROUPS} == st.VARIABLE_GROUPS
    assert '`time_convention = "TIMESTAMP_START, local standard time"`' in TEXT and "TIMESTAMP_START, local standard time" in st.__doc__
    assert "energy and soil are scored, and carbon counts as skill 0" in TEXT and "of each day: then only the 24-h variables are scored" in st.__doc__


def test_grid_variables():
    rows = table("grid")
    assert {r[0]: r[1] for r in rows} == sg.UNITS and len(rows) == len(sg.UNITS)
    assert {r[0]: set(r[2].split(", ")) for r in rows} == {v: {k for k, t in sg.TARGETS.items() if v in t.model} for v in sg.UNITS}


def test_statements_about_the_grid_scorer():
    assert "within 100,000 mm of 0" in TEXT and sg.LIMITS["water_storage"] == (-1e5, 1e5)
    assert {k for k, t in sg.TARGETS.items() if t.demean} == {"soil_moisture", "soil_stations", "water_storage"}  # "compared without their mean"
    late = TEXT.split("### Late test")[1].split("\n## ")[0]
    assert "2021-01-01 to 2023-12-31" in late and sg.test_years(late=True) == [2021, 2022, 2023] and all(f"`{v}`" in late for k in sg.LATE for v in sg.TARGETS[k].model)
    assert f"needs {sg.MIN_LATE} measured days in total, spread over at least two" in late
    assert sg.TARGETS["albedo"].model == ("sw_up", "sw_down")
    assert {"first", "last", "cells"} <= set(re.findall(r"self\.(\w+)", inspect.getsource(sg.Obs)))  # what the guide sends readers to


def test_process_scores():
    text = TEXT.split("### Process scores")[1].split("\n## ")[0]
    code = (REPO / "scripts/validate/landbench/score_towers.py").read_text()
    for row in ("EF_SWC", "GPP_VPD", "LE_dry_days", "GPP_dry_days"):
        assert f"`{row}`" in text and f'"{row}"' in code
    assert {f"{n}_{s}" for n in sg.MELT for s in ("mae", "failed")} <= set(re.findall(r"`(\w+)`", text)) and sg.MELT == {"half_melt": 0.5, "melt_out": 0.1}
    assert st.N_BINS == 5 and st.DRY == 0.1 and "five classes" in text and "driest tenth" in text


def test_headline():
    want = [[g, u, ", ".join(t)] for g, units in sg.HEADLINE.items() for u, t in units.items()]
    assert table("headline") == want


def test_split_and_files():
    split, grid = (json.loads((REPO / f"docs/landbench/{f}").read_text()) for f in ("splits_v2.json", "grid_split_v1.json"))
    assert split["test_years"] == list(range(2015, 2021)) and f"{len(split['train']) + len(split['test_space'])} flux towers" in TEXT
    assert f"{sum(grid['cells'].values()):,} land cells" in TEXT
    files = set(re.findall(r"(?:scripts|docs)/[\w/]+\.\w+", TEXT))
    assert len(files) >= 7 and all((REPO / f).exists() for f in files)
    stores = set(re.findall(r"ROOT/([\w/]+\.zarr)", TEXT))
    code = "".join(f.read_text() for f in (REPO / "scripts").glob("*/landbench/**/*.py"))
    assert len(stores) >= 5 and all(f"/{x}" in code for x in stores)
    if pathlib.Path(sg.ROOT).exists():
        assert all((pathlib.Path(sg.ROOT) / x).exists() for x in stores)


def test_commands(monkeypatch):
    """The printed commands pass the option parsers and reach score() with the printed files."""
    class Reached(Exception):
        pass

    def reached(*a, **k):
        raise Reached(*a)
    for name, mod, files in (("score_towers", st, ("MY_TOWERS.zarr", "MY_SCORES")), ("score_grid", sg, ("MY_GRID.zarr", f"{sg.ROOT}/baselines/grid/climatology", "MY_GRID_SCORES", False))):
        monkeypatch.setattr(mod, "score", reached)
        with pytest.raises(Reached) as e:
            mod.main(re.search(rf"^python scripts/validate/landbench/{name}.py (.*)$", TEXT, re.M).group(1).split())
        assert e.value.args == files
    monkeypatch.setattr(st, "compare", reached)
    with pytest.raises(Reached) as e:
        st.main(re.search(r"^python scripts/validate/landbench/score_towers.py (compare .*)$", TEXT, re.M).group(1).split())
    assert e.value.args == ("SCORES_A", "SCORES_B", "DIFFERENCE.csv") and "uncertainty.csv" in TEXT and st.INTERVAL == (0.025, 0.975)
    with pytest.raises(Reached) as e:
        sg.main("score m --climatology c --out o --late".split())
    assert e.value.args == ("m", "c", "o", True)
    assert "was fitted for another store, split or rule" in TEXT and "was fitted for another store, split or rule" in (REPO / "scripts/validate/landbench/score_grid.py").read_text()
