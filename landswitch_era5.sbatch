#!/bin/bash
#SBATCH -A bb1596 -p shared,compute -n1 --cpus-per-task=8 --mem=7500M -t 00:20:00 -J landsw_era5 -o /scratch/b/b381103/issue_logs/campaign_2026-12-29/landswitch/logs/era5-%j.out
# daily means of hourly ERA5 (2 m, surface and top-soil temperature, snow), 1 to 10 January 1979, on 1 degree
O=/scratch/b/b381103/issue_logs/campaign_2026-12-29/landswitch/era5; mkdir -p $O; cd $O; CDO=/sw/spack-levante/cdo-2.6.6-wzeku2/bin/cdo
for v in 167 235 139 141; do f=(); for d in 01 02 03 04 05 06 07 08 09 10; do f+=(/pool/data/ERA5/E5/sf/an/1H/$v/E5sf00_1H_1979-01-${d}_$v.grb); done
$CDO -s -O -f nc4 -remapnn,r360x181 -daymean -setgridtype,regularnn -mergetime "${f[@]}" $v.nc && ls -la $v.nc & done; wait
