#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH -o /burg/glab/users/pg2328/enso_logs/dec97/build_%j.out
set -euo pipefail
D=/burg/glab/users/pg2328/enso_logs/dec97; WT=$D/wt_run; T=/burg-archive/glab/users/pg2328/legoESM_wt_enso_diag/scripts/data
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
cd $WT; echo "HEAD $(git rev-parse --short HEAD) dirty $(git status --porcelain --untracked-files=no | wc -l)"
GP=/burg-archive/glab/users/ac5006/legoESM/data/amip/era5_ic_1979-01-01_gproxy.zarr
L21=/burg-archive/glab/users/pg2328/legoESM/data/amip_ic_upper/era5_ic_1979-01-01_gproxy_L21.zarr
mkdir -p $D/in
echo "== sst"; $PY -u $T/build_enso_dec97_inputs.py sst $D/in
for W in 1979-01-01 1997-12-01; do
  Y=${W:0:4}; M=$((10#${W:5:2})); DD=$((10#${W:8:2}))
  echo "== ic $W"
  $PY -u scripts/data/prep_era5_ic_from_zarr.py --year $Y --month $M --day $DD --hour 0 --out $D/in/era5_ic_${W}.zarr 2>&1 | tail -3
  $PY -u $T/build_enso_dec97_inputs.py gproxy $D/in/era5_ic_${W}.zarr $GP $D/in/era5_ic_${W}_gproxy.zarr
  $PY -u scripts/data/add_era5_upper_levels.py $D/in/era5_ic_${W}_gproxy.zarr $D/in/era5_ic_${W}_gproxy_L21.zarr 2>&1 | tail -2
done
echo "== CHECK rebuilt 1979 vs production L21"; $PY -u $T/build_enso_dec97_inputs.py cmp $D/in/era5_ic_1979-01-01_gproxy_L21.zarr $L21
echo "== stl 1997-12-01"; $PY -u $T/fetch_era5_stl.py $D/in/stl_19971201T00 1997-12-01T00:00 | tail -6
SD=/burg-archive/glab/users/pg2328/legoESM/data/legoesm_surfdata_c260716.nc
S1=/burg-archive/glab/users/pg2328/relwet_job/reland/out/soil_ic_fv3duo24_stage1.npz
E=$D/in/stl_19971201T00
echo "== land ic"; $PY -u scripts/data/regrid_land_ic.py --source $S1 --surfdata "$SD" --target-grid fv3_duo --target-resolution 24 \
  --era5-soil-t $E/stl1.nc $E/stl2.nc $E/stl3.nc $E/stl4.nc --era5-lsm $E/lsm.nc --era5-time 1997-12-01T00:00 \
  --out $D/in/soil_ic_fv3duo24_era5T_19971201_v3.npz 2>&1 | grep -v -i -E "cuda|plugin" | tail -3
md5sum $D/in/*.nc $D/in/*.npz
echo BUILD_DONE
