# usage: gaps_all.sh <repo> <outdir>.  Every recorded-gap table under two fixed XLA settings, plus the default.
O=$1/.physics-validator/icon_oracle; mkdir -p "$2"; lscpu | grep "Model name"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
for s in A B D; do
  case $s in
    A) export XLA_FLAGS=--xla_cpu_max_isa=SSE4_2 ;;
    B) export XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp" ;;
    D) export XLA_FLAGS= ;;
  esac
  mkdir -p "$2/$s"
  for n in cloudice_1mom sb2m graupel_1mom aes_muphys cloud_cover; do
    python $O/$n/port/smooth_gaps.py $O/$n/banked/fixtures --write "$2/$s/$n.json" > /dev/null 2> "$2/err" || { echo "FAILED $s $n"; tail -3 "$2/err"; }
  done
  python $O/cloudice2mom/port/smooth_gaps.py $O/cloudice2mom/banked/fixtures "$2/$s/cloudice2mom.json" > /dev/null 2> "$2/err" || { echo "FAILED $s cloudice2mom"; tail -3 "$2/err"; }
  python $O/aes_tmx/port/smooth_gaps.py $O/aes_tmx/banked --write "$2/$s/aes_tmx.json" > /dev/null 2> "$2/err" || { echo "FAILED $s aes_tmx"; tail -3 "$2/err"; }
  for r in turbtran turbdiff; do
    python $O/turbdiff/smooth_gaps.py $O/turbdiff/banked --routine $r --write "$2/$s/$r.json" > /dev/null 2> "$2/err" || { echo "FAILED $s $r"; tail -3 "$2/err"; }
  done
  (cd "$2" && sha256sum $s/*.json | sed 's/^/SHA /')
done
echo GAPS DONE
