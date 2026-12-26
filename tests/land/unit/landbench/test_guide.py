"""docs/landbench/README.md says what the scorers do: variables, units, targets, groups, years, files."""
import json
import pathlib
import re
import sys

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


def test_grid_variables():
    rows = table("grid")
    assert {r[0]: r[1] for r in rows} == sg.UNITS and len(rows) == len(sg.UNITS)
    assert {r[0]: set(r[2].split(", ")) for r in rows} == {v: {k for k, t in sg.TARGETS.items() if v in t.model} for v in sg.UNITS}


def test_headline():
    want = [[g, u, ", ".join(t)] for g, units in sg.HEADLINE.items() for u, t in units.items()]
    assert table("headline") == want


def test_split_and_files():
    split, grid = (json.loads((REPO / f"docs/landbench/{f}").read_text()) for f in ("splits_v2.json", "grid_split_v1.json"))
    assert split["test_years"] == list(range(2015, 2021)) and f"{len(split['train']) + len(split['test_space'])} flux towers" in TEXT
    assert f"{sum(grid['cells'].values()):,} land cells" in TEXT
    files = set(re.findall(r"(?:scripts|docs)/[\w/]+\.\w+", TEXT))
    assert len(files) >= 7 and all((REPO / f).exists() for f in files)
    if pathlib.Path(sg.ROOT).exists():
        stores = set(re.findall(r"ROOT/([\w/]+\.zarr)", TEXT))
        assert len(stores) >= 5 and all((pathlib.Path(sg.ROOT) / s).exists() for s in stores)
