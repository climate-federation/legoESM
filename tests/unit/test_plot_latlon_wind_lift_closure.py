"""Direct test for scripts/plot/plot_latlon_wind_lift_closure.py (#2862):
the figure renders and the printed before/after numbers show the old lift's
gap and the fixed lift's round-off closure."""
from scripts.plot.plot_latlon_wind_lift_closure import main


def test_plot_latlon_wind_lift_closure(tmp_path, capsys):
    out = tmp_path / "lift.png"
    main(str(out))
    assert out.stat().st_size > 0
    lines = dict(ln.split(": ", 1) for ln in capsys.readouterr().out.splitlines()
                 if ln.startswith(("energy", "momentum")))
    assert len(lines) == 2, lines
    for v in lines.values():
        before, after = (float(t) for t in v.split()[1::2])
        assert after < 1e-6 * before
