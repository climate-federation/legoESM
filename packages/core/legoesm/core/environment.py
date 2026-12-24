"""Runtime settings read at model setup, tracing or data load time."""
import os
from pathlib import Path


def phase_timers_enabled() -> bool:
    return os.environ.get("LEGOESM_PHASE_TIMERS") == "1"


def latlon_packed_exchange_setting() -> str:
    """Raw setting. The mesh resolver validates it before dispatch."""
    return os.environ.get("LEGOESM_LATLON_PACKED_EXCHANGE", "")


def cache_root() -> Path:
    root = os.environ.get("LEGOESM_CACHE_DIR") or Path.home() / ".cache" / "legoesm"
    return Path(root).expanduser()


def parse_cross_face_halo_env():
    """LEGOESM_SW_FB_CROSS_FACE_HALO -> d_sw5 divg ghost mode.

    0 = zero-ring (default), 1 = attenuated nearest-row ghost,
    2 = FAITHFUL certified k2e ring map (ED duogrid only).  Sampled at
    TRACE time (the FB step is jitted with static self): set it before
    model construction; changing it afterwards does not retrace.
    """
    raw = os.environ.get("LEGOESM_SW_FB_CROSS_FACE_HALO", "0")
    table = {"0": False, "1": True, "2": "faithful"}
    if raw not in table:
        raise ValueError(
            "LEGOESM_SW_FB_CROSS_FACE_HALO must be one of 0/1/2 "
            f"(zero-ring / nearest-row / faithful); got {raw!r}")
    return table[raw]
