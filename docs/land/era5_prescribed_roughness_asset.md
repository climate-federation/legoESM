# Shared ERA5 prescribed-land roughness asset

B19 (owner-approved option 1) selects a checksummed shared project asset and
staging recipe. This does not enable prescribed roughness by default or certify
its climate impact. The production prescribed-land deck still names the switch
as false. Enable it only with the roughness-bearing file explicitly selected.

## Published bytes and access

On Levante the shared asset directory is:

```
/work/bb1596/b381103/diffESM/shared_assets/prescribed_land
```

File: `era5_land_ts_hfss_hfls_alb_z0m_clim_1979-1998_1deg_v2.nc`.
SHA-256:

```
ae52fffe9963d33ce8d284681363a1e0ebb8be29c93258ab2c83af3ea50a8566
```

The same pin lives in `config/data_catalog.yaml`, dataset
`era5_prescribed_land_z0m_1979_1998`; the existing
`scripts/experiment/fetch_data.py` verifier honors its `sha256` field.
There is no public download endpoint. Readers need project filesystem access;
rebuilders also need access to `/pool/data/ERA5/E5` (DKRZ ERA5).
The directory's `provenance_v2.json` records all input hashes (100 monthly GRIB
files and the land mask), the builder
hash and Git revision, versions, grid, years and output hash. `cdo_version_v2.txt`
records the exact CDO build. The provenance JSON SHA-256 is
`0b87c3a5a2873c846579fcb03fb4cc554add5ade46a8dd45d868099d77ee0a49`.
Maintain these alongside the asset. Do not overwrite
the published filename with a rebuild: publish changed bytes under a new
version (version 1, without `_v2`, holds ocean values and no `land_fraction`;
the reader refuses it), review provenance and update the catalog pin together.

Stage into a run directory and verify **before** launching:

```bash
asset=/work/bb1596/b381103/diffESM/shared_assets/prescribed_land
name=era5_land_ts_hfss_hfls_alb_z0m_clim_1979-1998_1deg_v2.nc
mkdir -p data/prescribed_land
cp -n "$asset/$name" "data/prescribed_land/$name"
printf '%s  %s\n' \
  ae52fffe9963d33ce8d284681363a1e0ebb8be29c93258ab2c83af3ea50a8566 \
  "data/prescribed_land/$name" | sha256sum --check --strict
```

A pre-existing local file is preserved by `cp -n` and must pass the same check.
For the existing prescribed-land deck, explicitly add these run arguments:

```bash
--land-prescribed-z0m-from-file \
--land-prescribed-flux-file data/prescribed_land/era5_land_ts_hfss_hfls_alb_z0m_clim_1979-1998_1deg_v2.nc
```

## Rebuild recipe

Reuse `scripts/data/build_era5_prescribed_land.py`. The staged asset was built
with CDO 2.2.2 at `/sw/spack-levante/cdo-2.2.2-4z4icb/bin/cdo`.
Submit the following as a batch script from an installed repository:

```bash
#!/bin/bash
#SBATCH -A bb1596
#SBATCH -p compute
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 00:45:00
set -euo pipefail
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4
export LD_LIBRARY_PATH=/sw/spack-levante/openmpi-4.1.2-mnmady/lib:${LD_LIBRARY_PATH:-}
# Run from the repository root with its editable development environment.
.venv/bin/python -m scripts.data.build_era5_prescribed_land \
  --years 1979-1998 --grid r360x180 --out /path/to/new/rebuild.nc
sha256sum /path/to/new/rebuild.nc
```

The builder concatenates monthly means for 1979 through 1998 inclusive,
expands the reduced Gaussian rows to the regular N320 grid (`setgridtype,regularnn`),
multiplies by the ERA5 land mask, remaps conservatively (`remapcon,r360x180`),
takes `ymonmean` and divides by the remapped land fraction.
Pool paths are `sf/<kind>/1M/<code>/<prefix>_1M_<year>_<code>.grb`:

| Channel | Kind | Code | Prefix | Conversion |
| --- | --- | --- | --- | --- |
| ts | an | 235 | E5sf00 | K, unchanged |
| albedo | an | 243 | E5sf00 | dimensionless, unchanged |
| z0m | an | 244 | E5sf00 | m, unchanged |
| hfss | fc | 146 | E5sf12 | daily accumulation: negate and divide by 86400 s |
| hfls | fc | 147 | E5sf12 | daily accumulation: negate and divide by 86400 s |
| land_fraction | an | 172 | `an/IV/172/E5sf00_IV_INVARIANT_172.grb` | dimensionless, unchanged |

`provenance_v2.json` supplies the exact source paths and hashes to check before a
rebuild. Record the rebuilt file's hash, builder revision/hash, all source
hashes, CDO version output, NumPy and xarray versions; compare with the published
provenance. A different NetCDF library may produce different bytes even for the
same values: do not replace the catalog checksum merely to accept that output.

## Runtime and review boundaries

The host reader loads z0m only when requested. It uses land-masked bilinear
spatial interpolation and linear cyclic monthly interpolation. Positive source
roughness can become negative under polar extrapolation, so regridded roughness
must also be finite and positive; invalid data raises before model execution.
Log-space regridding is not selected by this unit.

In the prescribed land tile the file value replaces `land_prescribed_z0_m` for
the stress only; heat and water keep the fixed value. The tile's stress is
blended with the non-land stress by land fraction, and the external momentum
account books the same land stress. A nonfinite fresh prescribed stress propagates rather than selecting
the interactive land model's neutral fallback. Existing wind-direction and
friction-velocity regularizers are retained, including attenuation in calm wind.
Mixed-cell tests exercise the vector handoff and the Louis solver's rho*dz
momentum budget and, separately, the host pressure-mass dp/g budget, with
both vector components required to close to fp64 round-off.

The older PR-body climate scores, claimed equality to a campaign file, and
roughness/orography correlation have not been remeasured here and are not
acceptance evidence for this asset. Claude and GLM review follows this unit,
as required by its brief; no climate or production-default verdict is made.
