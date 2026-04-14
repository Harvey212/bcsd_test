#!/usr/bin/env python3
import argparse
import numpy as np
import xarray as xr


def first_numeric_data_var(ds: xr.Dataset) -> str:
    """Return the first data_var name whose dtype is not datetime64."""
    for name, da in ds.data_vars.items():
        if not np.issubdtype(da.dtype, np.datetime64):
            return name
    raise RuntimeError(
        "No numeric data variable found in dataset. "
        f"data_vars={[(k, str(v.dtype)) for k, v in ds.data_vars.items()]}"
    )


def drop_datetime_data_vars(ds: xr.Dataset) -> xr.Dataset:
    """Drop any datetime-like variables that appear as data_vars."""
    drop_names = [
        name for name, da in ds.data_vars.items()
        if np.issubdtype(da.dtype, np.datetime64)
    ]
    if drop_names:
        ds = ds.drop_vars(drop_names)
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bias_corrected", help="Bias corrected file, e.g. merra_bc_interp.nc")
    parser.add_argument("scale_file", help="Scaling-factor file, e.g. scale_factors.nc")
    parser.add_argument("fout", help="Output BCSD file, e.g. merra_bcsd.nc")
    parser.add_argument("--scale_min", type=float, default=0.2,
                        help="Minimum allowed scale factor")
    parser.add_argument("--scale_max", type=float, default=5.0,
                        help="Maximum allowed scale factor")
    args = parser.parse_args()

    # Load datasets
    scale = xr.open_dataset(args.scale_file)
    bc = xr.open_dataset(args.bias_corrected)

    scale = drop_datetime_data_vars(scale)
    bc = drop_datetime_data_vars(bc)

    scale_var = first_numeric_data_var(scale)
    bc_var = first_numeric_data_var(bc)

    # If scale file still has time coord, convert to dayofyear index
    if "time" in scale.coords:
        scale = scale.assign_coords(dayofyear=scale["time"].dt.dayofyear)
        scale = scale.swap_dims({"time": "dayofyear"})

    # Align coords if present
    if "lat" in bc.coords and "lat" in scale.coords:
        scale = scale.assign_coords(lat=bc["lat"])
    if "lon" in bc.coords and "lon" in scale.coords:
        scale = scale.assign_coords(lon=bc["lon"])

    scale_da_all = scale[scale_var]

    # Apply scaling day-by-day
    daydata = []
    for key, val in bc.groupby("time.dayofyear"):
        k = 365 if int(key) == 366 else int(key)
        sf = scale_da_all.sel(dayofyear=k)

        # Stabilize factors
        sf = xr.where(np.isfinite(sf), sf, 1.0)
        sf = xr.where(sf > 0, sf, 1.0)
        sf = sf.clip(min=args.scale_min, max=args.scale_max)

        out = val[bc_var] * sf
        out = out.clip(min=0.0)
        daydata.append(out)

    # Concatenate, sort by time, write output
    bcsd = xr.concat(daydata, dim="time", coords="minimal", compat="override").sortby("time")
    bcsd = bcsd.drop_vars("dayofyear", errors="ignore")
    bcsd = bcsd.rename("precipitation")
    
    bcsd = bcsd.mean(dim="dayofyear")

    xr.Dataset({"precipitation": bcsd}).to_netcdf(args.fout)


if __name__ == "__main__":
    main()








'''
  



#!/usr/bin/env python3
import argparse
import numpy as np
import xarray as xr


def first_numeric_data_var(ds: xr.Dataset) -> str:
    """Return the first data_var name whose dtype is not datetime64."""
    for name, da in ds.data_vars.items():
        if not np.issubdtype(da.dtype, np.datetime64):
            return name
    raise RuntimeError(
        "No numeric data variable found in dataset. "
        f"data_vars={[(k, str(v.dtype)) for k, v in ds.data_vars.items()]}"
    )


def drop_datetime_data_vars(ds: xr.Dataset) -> xr.Dataset:
    """Drop any datetime-like variables that appear as data_vars."""
    drop_names = [
        name for name, da in ds.data_vars.items()
        if np.issubdtype(da.dtype, np.datetime64)
    ]
    if drop_names:
        ds = ds.drop_vars(drop_names)
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bias_corrected", help="Bias corrected GCM/reanalysis file (e.g., merra_bc_interp.nc)")
    parser.add_argument("scale_file", help="NetCDF file with scaling factors (e.g., scale_factors.nc)")
    parser.add_argument("fout", help="Output BCSD file (e.g., merra_bcsd.nc)")
    args = parser.parse_args()

    # Load datasets
    scale = xr.open_dataset(args.scale_file)
    bc = xr.open_dataset(args.bias_corrected)

    # Build day-of-year mean scaling factors
    # (scale still has time dimension at this point)
    scale = scale.groupby("time.dayofyear").mean("time")

    # Sometimes CDO outputs cause datetime variables to appear as *data_vars*.
    # Remove them so we never multiply by datetime64.
    scale = drop_datetime_data_vars(scale)

    # Align coords if present (safe for 1D lat/lon)
    if "lat" in bc.coords and "lat" in scale.coords:
        scale = scale.assign_coords(lat=bc["lat"])
    if "lon" in bc.coords and "lon" in scale.coords:
        scale = scale.assign_coords(lon=bc["lon"])

    # Pick the numeric scale factor variable robustly
    scale_var = first_numeric_data_var(scale)
    
    
    scale_da_all = scale[scale_var]

    # Apply scaling day-by-day
    daydata = []
    for key, val in bc.groupby("time.dayofyear"):
        k = 365 if int(key) == 366 else int(key)
        sf = scale_da_all.sel(dayofyear=k)

        # val is a Dataset; explicitly use the DataArray
        daydata.append(val["bias_corrected"] * sf)

    # Concatenate, sort by time, write output
    bcsd = xr.concat(daydata, dim="time", coords="minimal", compat="override").sortby("time")
    
    
    bcsd = bcsd.drop_vars("dayofyear", errors="ignore")
    bcsd = bcsd.rename("precipitation")
    xr.Dataset({"precipitation": bcsd}).to_netcdf(args.fout)


if __name__ == "__main__":
    main()
'''