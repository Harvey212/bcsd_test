#!/bin/bash

cd data

# -----------------------------
# Input files
# -----------------------------
prism="TReAD_daily_RAINNC_1981-2022.nc"
era5_full="ERA5_on_CAM_subset_interp_cdo.nc"

# -----------------------------
# Domain settings
# -----------------------------
lon1=120.0
lon2=122.5
lat1=21.7
lat2=25.6

# -----------------------------
# Output / temp files
# -----------------------------
era5_crop="ERA5_taiwan_box.nc"
merra_grid="merra_grid"

prism_upscaled="prism_upscaled.nc"
merra_filled="merra_filled.nc"
merra_bc="merra_bc.nc"
merra_bc_interp="merra_bc_interp.nc"
prism_grid="prism_grid"
prism_reinterpolated="prism_reinterpolated.nc"
prism_interpolated_ydayavg="prism_interpolated_ydayavg.nc"
prism_interpolated_ydayavg_safe="prism_interpolated_ydayavg_safe.nc"
prism_ydayavg="prism_ydayavg.nc"
scale_factors="scale_factors.nc"
merra_bcsd="merra_bcsd.nc"

# obs temp
pr0="__pr.nc"
pr1="__pr_miss.nc"
pr2="__pr_filled.nc"
pr3="__pr_mmday.nc"
pr4="__pr_smooth.nc"

# modeled temp
tp0="__tp.nc"
tp1="__tp_mmday.nc"

# -----------------------------
# 1) Crop ERA5 to Taiwan box
# -----------------------------
echo "[1] Crop ERA5 to overlap region"
cdo -O sellonlatbox,${lon1},${lon2},${lat1},${lat2} "$era5_full" "$era5_crop"

echo "[2] Extract target grid from cropped ERA5"
cdo griddes "$era5_crop" > "$merra_grid"

# -----------------------------
# 2) Prepare observed precip
# -----------------------------
echo "[3] Prepare TReAD precipitation"

echo "    - select pr"
cdo -O selname,pr "$prism" "$pr0"

echo "    - convert fill value 1e36 to missing"
cdo -O setctomiss,1e36 "$pr0" "$pr1"

echo "    - fill spatial missing"
cdo -O fillmiss "$pr1" "$pr2"

echo "    - pr is already daily mm, keep as-is"
cdo -O mulc,1 "$pr2" "$pr3"

echo "    - smooth with 3x3 gridbox mean"
cdo -O gridboxmean,3,3 "$pr3" "$pr4"
#cp "$pr3" "$pr4"

echo "    - remap obs to cropped ERA5 grid using nearest neighbor"
cdo -O remapnn,"$merra_grid" "$pr4" "$prism_upscaled"

echo "    - quick check of remapped obs"
cdo sinfo "$prism_upscaled" | head -n 25
cdo -s outputtab,date,value -fldmean -setmisstoc,0 "$prism_upscaled" | head -n 10

# -----------------------------
# 3) Prepare modeled precip
# -----------------------------
echo "[4] Prepare ERA5 precipitation"

echo "    - select tp"
cdo -O selname,tp "$era5_crop" "$tp0"

echo "    - ERA5 tp is daily in meters, convert to mm/day"
cdo -O mulc,1000 "$tp0" "$tp1"

echo "    - fill spatial missing"
cdo -O fillmiss "$tp1" "$merra_filled"

echo "    - quick check of modeled tp"
cdo sinfo "$merra_filled" | head -n 25
cdo -s outputtab,date,value -fldmean -setmisstoc,0 "$merra_filled" | head -n 10

# -----------------------------
# 4) Bias correction
# -----------------------------
echo "[5] Run quantile-mapping bias correction"
python ../merra_prism_example.py "$prism_upscaled" "$merra_filled" pr tp "$merra_bc" --njobs 1

echo "    - check bias-corrected file"
ncdump -h "$merra_bc" | head -n 60

# -----------------------------
# 5) Remap BC result back to obs grid
# -----------------------------
echo "[6] Remap bias-corrected field back to PRISM/TReAD grid"
cdo griddes "$prism" > "$prism_grid"
cdo -O remapnn,"$prism_grid" "$merra_bc" "$merra_bc_interp"

# -----------------------------
# 6) Spatial scaling factors
# -----------------------------
echo "[7] Build spatial scaling factors"
cdo -O remapnn,"$prism_grid" "$prism_upscaled" "$prism_reinterpolated"

# use cleaned daily-mm obs climatology, not raw file
cdo -O ydayavg "$prism_reinterpolated" "$prism_interpolated_ydayavg"
cdo -O ydayavg "$pr3" "$prism_ydayavg"

echo "    - stabilize denominator with floor = 1 mm/day"
cdo -O maxc,1 "$prism_interpolated_ydayavg" "$prism_interpolated_ydayavg_safe"

echo "    - compute scale factors"
cdo -O div "$prism_ydayavg" "$prism_interpolated_ydayavg_safe" "$scale_factors"

echo "    - quick diagnostics for scale factors"
cdo -s outputtab,value -fldmin "$scale_factors" | head
cdo -s outputtab,value -fldmean "$scale_factors" | head
cdo -s outputtab,value -fldmax "$scale_factors" | head

# -----------------------------
# 7) Final BCSD
# -----------------------------
echo "[8] Apply spatial scaling"
python ../spatial_scaling.py "$merra_bc_interp" "$scale_factors" "$merra_bcsd" \
    --scale_min 0.2 --scale_max 5.0

echo "[DONE] Final output: $merra_bcsd"

# -----------------------------
# cleanup
# -----------------------------
rm -f \
  "$pr0" "$pr1" "$pr2" "$pr3" "$pr4" \
  "$tp0" "$tp1" \
  "$prism_interpolated_ydayavg_safe"