#!/usr/bin/env bash
# Make production's surface file legoesm_surfdata_c261231.nc on this machine, from public downloads only.
#
#   scripts/data/stage_production_surfdata.sh [FOLDER] [--download-only]
#
# FOLDER (default: data/ of the repository) receives the file.  No login is needed.  It takes our map c260716 from
# Zenodo and FAO's Harmonized World Soil Database (HWSD v2.0), and adds the organic matter of the soil to the map with
# build_legoesm_surfdata.py.  Run again it changes nothing.
#
# Compute nodes often have no internet: run it once on a login or transfer node.  Measured on Levante: 9 minutes on
# one core, 3.5 GB of memory, 110 MB of downloads, 2 GB of disk space while it builds.
# Where that is too much for a login node: --download-only there, then the same command without it inside a batch job,
# which needs no internet any more.
#
# Needs curl, sha256sum and a Python that imports legoesm (PY, default "python").
# Licences: map CC BY 4.0 (Zenodo 10.5281/zenodo.21401647); HWSD v2.0 by FAO and IIASA, CC BY-NC-SA 4.0 in FAO's
# catalogue.  ISRIC offers its table as SQLite, which Python reads itself (FAO's own .mdb needs mdbtools).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$REPO/data" BUILD=1
for a in "$@"; do
    case "$a" in
        --download-only) BUILD=0 ;;
        -*) echo "unknown option $a" >&2; exit 2 ;;
        *) DIR="$a" ;;
    esac
done
OUT="$DIR/legoesm_surfdata_c261231.nc"
if [[ -e "$OUT" ]]; then echo "present: $OUT"; exit 0; fi
mkdir -p "$DIR/hwsd2"
DOWNLOAD="" TMP=""
trap 'rm -f -- "$DOWNLOAD"; if [[ -n "$TMP" ]]; then rm -rf -- "$TMP"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

fetch() {  # sha256 url file
    if [[ ! -e "$3" ]]; then
        echo "download: $2"
        DOWNLOAD="$(mktemp "$3.XXXXXX")"
        curl -fL --retry 3 --retry-delay 5 -sS -o "$DOWNLOAD" "$2" || { echo "FAILED: download of $3 from $2" >&2; exit 4; }
        echo "$1  $DOWNLOAD" | sha256sum -c --status || { echo "FAILED: $3 from $2 is not the expected file (sha256)" >&2; exit 4; }
        # mktemp starts at 0600; publish with normal file permissions for this umask.
        local mode
        printf -v mode '%03o' "$((0666 & ~$(umask)))"
        chmod "$mode" "$DOWNLOAD"
        # Coreutils 9.2--9.4 return failure when -n skips an existing file.
        mv -n -- "$DOWNLOAD" "$3" || [[ -f "$3" ]]
        rm -f -- "$DOWNLOAD"
    fi
    echo "$1  $3" | sha256sum -c --status || { echo "FAILED: $3 is there but is not the expected file (sha256); move it away" >&2; exit 4; }
}
fetch c921f5f7c55735ca5ccdd0cb0e4251d8432f7c35da98629136c49a284615d026 \
    https://zenodo.org/records/21401647/files/legoesm_surfdata_c260716.nc "$DIR/legoesm_surfdata_c260716.nc"
fetch 55612130174f228f48d0691a2e01ab92150617dfd0d6605e65e3619eb5c123d8 \
    https://s3.eu-west-1.amazonaws.com/data.gaezdev.aws.fao.org/HWSD/HWSD2_RASTER.zip "$DIR/hwsd2/HWSD2_RASTER.zip"
fetch e15379e80c075f4a30e1ee3da48675c9094c93d5880509abc57d8d4d87e61b94 \
    https://files.isric.org/public/documents/HWSD2.sqlite "$DIR/hwsd2/HWSD2.sqlite"
if [[ $BUILD == 0 ]]; then echo "downloads complete; run again without --download-only to build $OUT"; exit 0; fi

PY="${PY:-python}"
TMP="$(mktemp -d "$DIR/hwsd2/build.XXXXXX")"
"$PY" -m zipfile -e "$DIR/hwsd2/HWSD2_RASTER.zip" "$TMP"
JAX_PLATFORMS=cpu "$PY" "$REPO/scripts/data/build_legoesm_surfdata.py" --hwsd-bil "$TMP/HWSD2.bil" \
    --hwsd-attr "$DIR/hwsd2/HWSD2.sqlite" --intermediate "$TMP/soil.nc" --rows-per-chunk 1 \
    --add-organic-to "$DIR/legoesm_surfdata_c260716.nc" --out "$TMP/out.nc"
mv -n -- "$TMP/out.nc" "$OUT" || [[ -f "$OUT" ]]
echo "made: $OUT"
