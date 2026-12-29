#!/bin/bash
# ERA5 drag map of the CAM6 arm (deck key era5_drag_map), from the DKRZ ERA5 pool:
#   sbatch scripts/cluster/wb_classical/drag_map.sbatch <checkout> <deck> <scratch folder>
#SBATCH --account=bb1596
#SBATCH --partition=shared,compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=15000M
#SBATCH --time=00:12:00
#SBATCH --job-name=wb_drag_map
#SBATCH --output=%x_%j.out
set -euo pipefail
WT=${1:?checkout}; DECK=${2:?deck}; export O=${3:?scratch folder} E=/pool/data/ERA5/E5
PY=${PY:-/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python}
source /etc/profile.d/modules.sh; module load cdo; mkdir -p "$O"
one() {
  set -euo pipefail; c=$1; d=$2; h=-selhour,0,6,12,18
  test ! -s "$O/${c}_$d.nc" || return 0
  case $c in
    134) cdo -s -O -f nc4 -remapcon,t63grid -setgridtype,regular $h $E/sf/an/1H/134/E5sf00_1H_${d}_134.grb "$O/tmp_${c}_$d.nc";;
    180|181) cdo -s -O -f nc4 -remapcon,t63grid -setgridtype,regular $h $E/sf/fc/1H/$c/E5sf12_1H_${d}_$c.grb "$O/tmp_${c}_$d.nc";;
    130) cdo -s -O -f nc4 sp2gp -sp2sp,63 $h -sellevel,132 $E/ml/an/1H/130/E5ml00_1H_${d}_130.grb "$O/tmp_${c}_$d.nc";;
    131|132)   # the pool's model-level wind is vorticity (138) and divergence (155)
      for q in 155 138; do cdo -s -O sp2sp,63 $h -sellevel,132 $E/ml/an/1H/$q/E5ml00_1H_${d}_$q.grb "$O/tmp_${c}_${q}_$d.grb"; done
      cdo -s -O merge "$O/tmp_${c}_155_$d.grb" "$O/tmp_${c}_138_$d.grb" "$O/tmp_${c}_dv_$d.grb"
      cdo -s -O -f nc4 dv2uv "$O/tmp_${c}_dv_$d.grb" "$O/tmp_${c}_uv_$d.nc"
      cdo -s -O selname,"$(cdo -s showname "$O/tmp_${c}_uv_$d.nc" | awk -v i=$((c-130)) '{print $i}')" "$O/tmp_${c}_uv_$d.nc" "$O/tmp_${c}_$d.nc"
      rm -f "$O"/tmp_${c}_{155,138,dv}_$d.grb "$O/tmp_${c}_uv_$d.nc";;
  esac
  mv "$O/tmp_${c}_$d.nc" "$O/${c}_$d.nc"
}
export -f one
for m in 01 02 03 04 05 06 07 08 09 10 11 12; do for d in 05 20; do for c in 130 131 132 134 180 181; do echo "$c 2017-$m-$d"; done; done; done \
  | xargs -P 16 -L 1 bash -c 'one $0 $1'
cd "$WT"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
"$PY" scripts/data/build_wb_drag_map.py --config "$DECK" --fields "$O"
