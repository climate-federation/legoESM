"""Call-time settings shared by the substrate and model components."""

from pathlib import Path

import pytest

from legoesm.core import environment


@pytest.mark.parametrize("value", [None, "", "1", "invalid"])
def test_environment_settings(monkeypatch, tmp_path, value):
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("LEGOESM_PHASE_TIMERS", "LEGOESM_LATLON_PACKED_EXCHANGE",
                "LEGOESM_CACHE_DIR", "LEGOESM_SW_FB_CROSS_FACE_HALO"):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    assert environment.phase_timers_enabled() is (value == "1")
    assert environment.latlon_packed_exchange_setting() == (value or "")
    assert environment.cache_root() == (
        tmp_path / ".cache" / "legoesm" if not value else Path(value)
    )
    if value in ("", "invalid"):
        with pytest.raises(ValueError, match="LEGOESM_SW_FB_CROSS_FACE_HALO"):
            environment.parse_cross_face_halo_env()
    else:
        assert environment.parse_cross_face_halo_env() is (value == "1")


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LEGOESM_CACHE_DIR", "~/custom")
    assert environment.cache_root() == tmp_path / "custom"
    monkeypatch.setenv("LEGOESM_SW_FB_CROSS_FACE_HALO", "0")
    assert environment.parse_cross_face_halo_env() is False
    monkeypatch.setenv("LEGOESM_SW_FB_CROSS_FACE_HALO", "2")
    assert environment.parse_cross_face_halo_env() == "faithful"
