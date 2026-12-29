#!/bin/bash
#SBATCH --job-name=gcb2026_fetch
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
# Fetch TRENDY-GCB2026 land forcing + GCB2026 land benchmark references
# (incl. TRENDY S3 gridded GPP and FLUXCOM-X-BASE GPP).
# Resumable: re-submit after a failure; finished files (size == index size) are skipped.
# Usage: GCB_ROOT=/work/bb1596/b381103/diffESM/data/gcb2026 sbatch fetch_gcb2026.sbatch
set -euo pipefail
ROOT=${GCB_ROOT:?set GCB_ROOT}
NPAR=${NPAR:-8}
cd "$ROOT"
mkdir -p meta refs forcing
# One fetch per ROOT: overlapping jobs would share .part files and the manifest.
exec 9> .fetch.lock
flock -n 9 || { echo "another fetch holds $ROOT/.fetch.lock"; exit 1; }

INDEX_URL=https://raw.githubusercontent.com/mdosullivan/GCB/main/fileIndex_merged_v5.json
curl -fsS --retry 5 -o meta/fileIndex_merged_v5.json "$INDEX_URL"
sha256sum meta/fileIndex_merged_v5.json | tee meta/fileIndex.sha256
date -u +%FT%TZ > meta/fetched_utc.txt

# Forcing: trendyv15-gcb2026-input/<rest> is served at gcb-2026/land/input/<rest>.
# Radiation/Raw is skipped: Radiation/Processed holds the same fields, already processed.
python3 -I - meta/fileIndex_merged_v5.json > meta/forcing_list.tsv <<'PY'
import json, sys
pre = "trendyv15-gcb2026-input/"
for path, size, _ in json.load(open(sys.argv[1])):
    if not path.startswith(pre) or path.endswith("/") or "/Radiation/Raw/" in path:
        continue
    rest = path[len(pre):]
    print(f"https://s3.eu-west-1.wasabisys.com/gcb-2026/land/input/{rest}\t{size}\tforcing/{rest}")
PY

# TRENDY-GCB2026 ensemble summaries (zonal NBP text files) for ensemble ranking.
python3 -I - meta/fileIndex_merged_v5.json >> meta/forcing_list.tsv <<'PY'
import json, sys
pre = "trendyv15-gcb2026/"
for path, size, _ in json.load(open(sys.argv[1])):
    if path.startswith(pre) and "zonal" in path.lower() and not path.endswith("/"):
        rest = path[len(pre):]
        print(f"https://s3.eu-west-1.wasabisys.com/gcb-2026/land/output/{rest}\t{size}\ttrendy_ensemble/{rest}")
PY

# TRENDY-GCB2026 gridded GPP, S3 (historical land use: the nearest TRENDY analog of a
# fixed present-day-cover run), every model, as a GPP benchmark (votes 2026-12-07).
python3 -I - meta/fileIndex_merged_v5.json >> meta/forcing_list.tsv <<'PY'
import json, re, sys
pre = "trendyv15-gcb2026/"
for path, size, _ in json.load(open(sys.argv[1])):
    if path.startswith(pre) and re.search(r"_S3_gpp\.nc(\.gz|\.tar\.gz)?$", path):
        rest = path[len(pre):]
        print(f"https://s3.eu-west-1.wasabisys.com/gcb-2026/land/output/{rest}\t{size}\ttrendy_gpp/{rest}")
PY

# Per-model land fraction / area files for the TRENDY gpp above: TRENDY fluxes are
# per m2 of LAND, so grid totals need each model's own land weighting (votes
# 2026-12-10).  The S3 copies where a model ships any, else its S0 copies.
python3 -I - meta/fileIndex_merged_v5.json >> meta/forcing_list.tsv <<'PY'
import json, re, sys
pre = "trendyv15-gcb2026/"
pat = re.compile(r"(oceanCoverFrac|land_fraction|sftlf|landmask|gridArea|areacell[ar]|_area|LAND_AREA_[^/]*)\.nc$")
hits = {}
for path, size, _ in json.load(open(sys.argv[1])):
    if path.startswith(pre) and pat.search(path):
        model, exp, name = path[len(pre):].split("/")
        hits.setdefault(model, {}).setdefault(exp, []).append((path, size, name))
for model, by_exp in sorted(hits.items()):
    for path, size, name in by_exp.get("S3") or by_exp.get("S0") or []:
        rest = path[len(pre):]
        print(f"https://s3.eu-west-1.wasabisys.com/gcb-2026/land/output/{rest}\t{size}\ttrendy_gpp/{model}/ancil/{name}")
PY

# GCB2026 budget references (sizes unknown in advance: 0 = accept any non-empty file).
for u in \
  https://globalcarbonbudget.org/data2026/gcb2026_sland_2methods_1990-2025_maps.nc \
  https://globalcarbonbudget.org/data2026/gcb2026_sland_2016-2025_maps.nc \
  https://globalcarbonbudget.org/data2026/Land_carbon_uptake_DGVMs_drivers_gridded_GCB2026_2016-2025_mean.nc \
  https://globalcarbonbudget.org/data2026/Landuse_carbon_flux_gridded_GCB2026_2016-2025_mean.nc ; do
  printf '%s\t0\trefs/%s\n' "$u" "$(basename "$u")" >> meta/forcing_list.tsv
done
printf '%s\t0\trefs/%s\n' "https://globalcarbonbudget.org/download/3700/" "Global_Carbon_Budget_v2026.xlsx" >> meta/forcing_list.tsv
printf '%s\t0\trefs/%s\n' "https://globalcarbonbudget.org/download/3718/" "GCB2026_dataset_descriptions.pdf" >> meta/forcing_list.tsv

echo "files: $(wc -l < meta/forcing_list.tsv)  bytes: $(awk -F'\t' '{s+=$2} END{print s}' meta/forcing_list.tsv)"

fetch_one() {
  url=$1; size=$2; dest=$3
  # A file only reaches its final name after curl succeeded, so an existing dest is complete.
  if [ -f "$dest" ] && { [ "$size" = 0 ] || [ "$(stat -c %s "$dest")" = "$size" ]; }; then return 0; fi
  mkdir -p "$(dirname "$dest")"
  part="$dest.part"
  if [ "$size" = 0 ] || { [ -f "$part" ] && [ "$(stat -c %s "$part")" -gt "$size" ]; }; then rm -f "$part"; fi
  if [ "$size" = 0 ]; then
    curl -fsSL --retry 8 --retry-delay 20 -o "$part" "$url" || { echo "FAIL $url"; return 0; }
  else
    curl -fsSL --retry 8 --retry-delay 20 -C - -o "$part" "$url" || { echo "FAIL $url"; return 0; }
  fi
  # The old file goes only when its replacement is here and has the right size.
  [ "$size" = 0 ] || [ "$(stat -c %s "$part")" = "$size" ] || { echo "FAIL size $url"; return 0; }
  mv -f "$part" "$dest"
}
export -f fetch_one
# Paths and URLs contain no whitespace, so three fields per call is unambiguous.
tr '\t' ' ' < meta/forcing_list.tsv | xargs -P "$NPAR" -n 3 bash -c 'fetch_one "$@"' _

# Verify every file against the index size; non-zero exit if anything is missing or short.
bad=0
while IFS=$'\t' read -r url size dest; do
  if [ ! -s "$dest" ]; then echo "MISSING $dest"; bad=$((bad+1));
  elif [ "$size" != 0 ] && [ "$(stat -c %s "$dest")" != "$size" ]; then echo "SIZE $dest $(stat -c %s "$dest") != $size"; bad=$((bad+1)); fi
done < meta/forcing_list.tsv
# Reference files (size 0 in the manifest) have no index size: check their format signature.
sig_ok() {
  head -c 4 "$1" | od -An -tx1 | tr -d ' \n' | grep -qE "^($2)"
}
while IFS=$'\t' read -r url size dest; do
  [ "$size" = 0 ] && [ -s "$dest" ] || continue
  case "$dest" in
    *.nc)   pat='894844|43444601|43444602|43444605' ;;  # netCDF4/HDF5, or classic CDF v1/v2/v5
    *.xlsx) pat='504b' ;;
    *.pdf)  pat='25504446' ;;
    *) echo "UNKNOWN $dest"; bad=$((bad+1)); continue ;;
  esac
  sig_ok "$dest" "$pat" || { echo "FORMAT $dest"; bad=$((bad+1)); }
done < meta/forcing_list.tsv
# FLUXCOM-X-BASE monthly 0.5 deg GPP (Nelson et al. 2024, DOI 10.18160/5NZG-JMJE, CC-BY-4.0),
# ICOS Carbon Portal, newest versions as of 2026-12-07.  The collection ends in 2021.
# Each line: ICOS sha256 (base64url; its first 24 chars are the object id), size, file name.
mkdir -p refs/fluxcom_x
sha256() {
  python3 -I -c 'import base64,hashlib,sys; print(base64.urlsafe_b64encode(hashlib.sha256(open(sys.argv[1],"rb").read()).digest()).decode().rstrip("="))' "$1" 2>/dev/null || true
}
while read -r hash size name; do
  dest=refs/fluxcom_x/$name
  [ "$(sha256 "$dest")" = "$hash" ] && continue
  # An existing file is replaced only by one with the right checksum.
  if curl -fsSL -b "" --retry 8 --retry-delay 20 -o "$dest.part" \
      "https://data.icos-cp.eu/licence_accept?ids=%5B%22${hash:0:24}%22%5D" && [ "$(sha256 "$dest.part")" = "$hash" ]; then
    mv -f "$dest.part" "$dest"
  else
    echo "SHA256 $dest"; bad=$((bad+1))
  fi
done <<'EOF'
4CodX89O7h5PsI3_wRZph9aIkgZtdx5noRriM1yQg1o 5120751 GPP_2016_050_monthly.nc
o8Ng_Bhe522aX5Bx1D-_Ji8M4hfvaRe18dnLYLs4NPU 5121485 GPP_2017_050_monthly.nc
igV0mc5wRcUmJUeultXUrhAsX0MbQNHDkHMFazIyMIY 5123520 GPP_2018_050_monthly.nc
1K1U7jdeC90ZpLU9n30Sw52Cx0l6d9sFZIPi_8_XRp8 5121732 GPP_2019_050_monthly.nc
kJlUrote7lEheUmAh0BMg68ee3z3e1ilZ-AaBCWfO4I 5119815 GPP_2020_050_monthly.nc
xDA7b1BwApKmg2qBFs52RrlVdi1CSS4oR4Fa7I244WY 5119913 GPP_2021_050_monthly.nc
EOF
echo "VERIFY bad=$bad"
if [ "$bad" = 0 ]; then echo "FETCH COMPLETE"; exit 0; fi
exit 1
