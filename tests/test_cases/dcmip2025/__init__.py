"""Compatibility wrapper for relocated DCMIP-2025 test cases."""

from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025 import (
    apply_small_earth_scaling,
    dcmip25_tc1_init,
    dcmip25_tc1_topography,
    legoesm_tc2_init,
    legoesm_tc2a_topography,
    legoesm_tc2b_topography,
    dcmip25_tc3_init,
)

__all__ = [
    "apply_small_earth_scaling",
    "dcmip25_tc1_init",
    "dcmip25_tc1_topography",
    "legoesm_tc2_init",
    "legoesm_tc2a_topography",
    "legoesm_tc2b_topography",
    "dcmip25_tc3_init",
]
