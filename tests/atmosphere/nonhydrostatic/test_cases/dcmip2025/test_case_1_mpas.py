"""DCMIP-2025 Test Case 1 on the MPAS Voronoi mesh.

The initial state lives in the package (production scripts use it too).
"""

from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import (  # noqa: F401
    TC1_MPAS_PARAMS as TC1_PARAMS,
    dcmip25_tc1_init_mpas,
)
