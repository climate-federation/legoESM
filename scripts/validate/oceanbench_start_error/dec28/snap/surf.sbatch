#!/bin/bash
#SBATCH --job-name=ob28_surf
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --mem=0
#SBATCH --time=01:15:00
#SBATCH --chdir=/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/snap
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# surf.sbatch <first line> : up to 8 runs of surf_list.txt from that line, 16 cores each
i=0; bad=0; p=()
while read -r arm date; do
  c=$((16 * i)); taskset -c $c-$((c + 15)) bash one.sh "$arm" "$date" > "${arm}_$date.log" 2>&1 < /dev/null &
  p[$i]=$!; i=$((i + 1))
done < <(sed -n "$1,$(($1 + 7))p" surf_list.txt)
for q in "${p[@]}"; do wait "$q" || bad=$((bad + 1)); done
echo "runs $i failed $bad"; test $bad -eq 0
