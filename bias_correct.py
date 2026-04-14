# -*- coding: utf-8 -*-

import numpy as np
import xarray as xray
from joblib import Parallel, delayed

from qmap import QMap

np.seterr(invalid="ignore")


def _coord_name(ds, candidates):
    for c in candidates:
        if c in ds.coords:
            return c
    for c in candidates:
        if c in ds.variables:
            return c
    raise KeyError(
        f"None of {candidates} found in dataset. "
        f"Found coords={list(ds.coords)} vars={list(ds.variables)}"
    )


def mapper(x, y, train_num, step=0.1):
    qmap = QMap(step=step)
    qmap.fit(x[:train_num], y[:train_num], axis=0)
    return qmap.predict(y)


def nanarray(size):
    arr = np.empty(size)
    arr[:] = np.nan
    return arr


def convert_to_float32(ds):
    for var in ds.data_vars:
        if ds[var].dtype == "float64":
            ds[var] = ds[var].astype("float32", copy=False)
    return ds


class BiasCorrectDaily:
    """
    A class which can perform bias correction on daily data.

    The process applied is based on the bias correction process applied by
    the NASA NEX team:
    https://nex.nasa.gov/nex/static/media/other/NEX-GDDP_Tech_Note_v1_08June2015.pdf

    This process does NOT require temporal disaggregation from monthly to daily
    time steps. Instead pooling is used to capture a greater range of variability.
    """

    def __init__(self, pool=15, max_train_year=np.inf, step=0.1):
        self.pool = pool
        self.max_train_year = max_train_year
        self.step = step

    def bias_correction(self, obs, modeled, obs_var, modeled_var, njobs=1):
        # -----------------------------
        # sanity checks
        # -----------------------------
        if "time" not in obs.coords or obs.sizes.get("time", 0) == 0:
            raise RuntimeError(
                f"OBS has empty or missing time coord. "
                f"sizes={dict(obs.sizes)} coords={list(obs.coords)}"
            )

        if "time" not in modeled.coords or modeled.sizes.get("time", 0) == 0:
            raise RuntimeError(
                f"MODELED has empty or missing time coord. "
                f"sizes={dict(modeled.sizes)} coords={list(modeled.coords)}"
            )

        if obs_var not in obs.data_vars:
            raise KeyError(f"{obs_var} not found in obs dataset. vars={list(obs.data_vars)}")

        if modeled_var not in modeled.data_vars:
            raise KeyError(f"{modeled_var} not found in modeled dataset. vars={list(modeled.data_vars)}")

        # -----------------------------
        # align times by day
        # -----------------------------
        obs = obs.assign_coords(time=obs.time.dt.floor("D"))
        modeled = modeled.assign_coords(time=modeled.time.dt.floor("D"))

        d1 = obs.time.values
        d2 = modeled.time.values
        intersection = np.intersect1d(d1, d2)

        if intersection.size == 0:
            obs_info = f"len={d1.size}"
            mod_info = f"len={d2.size}"

            if d1.size:
                obs_info += f" range=[{d1[0]}..{d1[-1]}]"
            if d2.size:
                mod_info += f" range=[{d2[0]}..{d2[-1]}]"

            raise RuntimeError(
                f"No overlapping daily timesteps after flooring. "
                f"obs({obs_info}), modeled({mod_info})"
            )

        obs = obs.sel(time=intersection)
        modeled = modeled.sel(time=intersection)

        dayofyear = obs["time.dayofyear"]

        # -----------------------------
        # coordinate names
        # -----------------------------
        lat_name = _coord_name(modeled, ["lat", "latitude", "y"])
        lon_name = _coord_name(modeled, ["lon", "longitude", "x"])

        lat_vals = modeled[lat_name].values
        lon_vals = modeled[lon_name].values

        # -----------------------------
        # initialize output
        # -----------------------------
        mapped_data = np.zeros(
            shape=(intersection.shape[0], lat_vals.shape[0], lon_vals.shape[0]),
            dtype=np.float32,
        )

        # -----------------------------
        # loop through each day of year
        # -----------------------------
        unique_days = np.unique(dayofyear.values)

        for day in unique_days:
            # Correct wraparound for 1..366 indexing
            dayrange = ((np.arange(day - self.pool, day + self.pool + 1) - 1) % 366) + 1
            days = np.isin(dayofyear.values, dayrange)

            subobs = obs.isel(time=np.where(days)[0])
            submodeled = modeled.isel(time=np.where(days)[0])

            sub_curr_day_rows = np.where(subobs["time.dayofyear"].values == day)[0]
            curr_day_rows = np.where(obs["time.dayofyear"].values == day)[0]

            train_idx = np.where(subobs["time.year"] <= self.max_train_year)[0]
            if train_idx.size == 0:
                continue

            # Off-by-one fix: slicing x[:train_num] excludes endpoint,
            # so we need +1 to include the last valid training row.
            train_num = train_idx[-1] + 1

            jobs = []
            for lat in lat_vals:
                X_lat = subobs.sel(
                    {lat_name: lat, lon_name: lon_vals},
                    method="nearest",
                )[obs_var].values

                Y_lat = submodeled.sel(
                    {lat_name: lat, lon_name: lon_vals}
                )[modeled_var].values

                jobs.append(delayed(mapper)(X_lat, Y_lat, train_num, self.step))

            day_mapped = np.asarray(Parallel(n_jobs=njobs)(jobs))[:, sub_curr_day_rows]
            day_mapped = np.swapaxes(day_mapped, 0, 1)
            mapped_data[curr_day_rows, :, :] = day_mapped.astype(np.float32, copy=False)

        # -----------------------------
        # build output dataset
        # -----------------------------
        dr = xray.DataArray(
            mapped_data,
            coords=[obs["time"].values, lat_vals, lon_vals],
            dims=["time", lat_name, lon_name],
            name="bias_corrected",
        )

        dr.attrs["gridtype"] = "latlon"

        ds = xray.Dataset({"bias_corrected": dr})

        # Align only to modeled precip grid/time
        template = modeled[[modeled_var]]
        ds = ds.reindex_like(template)

        # Explicitly copy coordinate metadata so CDO sees lon/lat
        for cname in [lat_name, lon_name]:
            if cname in modeled.coords:
                ds[cname].attrs = modeled[cname].attrs.copy()

        if "time" in modeled.coords:
            ds["time"].attrs = modeled["time"].attrs.copy()

        return ds


















'''
# -*- coding: utf-8 -*-

import pickle
import os, sys

import numpy as np
import xarray as xray
from joblib import Parallel, delayed

from qmap import QMap

np.seterr(invalid='ignore')


def _coord_name(ds, candidates):
    for c in candidates:
        if c in ds.coords:
            return c
    for c in candidates:
        if c in ds.variables:
            return c
    raise KeyError(
        f"None of {candidates} found in dataset. "
        f"Found coords={list(ds.coords)} vars={list(ds.variables)}"
    )


def mapper(x, y, train_num, step=0.01):
    qmap = QMap(step=step)
    qmap.fit(x[:train_num], y[:train_num], axis=0)
    return qmap.predict(y)


def nanarray(size):
    arr = np.empty(size)
    arr[:] = np.nan
    return arr


def convert_to_float32(ds):
    for var in ds.data_vars:
        if ds[var].dtype == 'float64':
            ds[var] = ds[var].astype('float32', copy=False)
    return ds


class BiasCorrectDaily():
    """A class which can perform bias correction on daily data.

    The process applied is based on the bias correction process applied by
    the NASA NEX team:
    https://nex.nasa.gov/nex/static/media/other/NEX-GDDP_Tech_Note_v1_08June2015.pdf

    This process does NOT require temporal disaggregation from monthly to daily
    time steps. Instead pooling is used to capture a greater range of variability.
    """

    def __init__(self, pool=15, max_train_year=np.inf, step=0.1):
        self.pool = pool
        self.max_train_year = max_train_year
        self.step = step

    def bias_correction(self, obs, modeled, obs_var, modeled_var, njobs=1):
        # -----------------------------
        # sanity checks
        # -----------------------------
        if "time" not in obs.coords or obs.sizes.get("time", 0) == 0:
            raise RuntimeError(
                f"OBS has empty or missing time coord. "
                f"sizes={dict(obs.sizes)} coords={list(obs.coords)}"
            )

        if "time" not in modeled.coords or modeled.sizes.get("time", 0) == 0:
            raise RuntimeError(
                f"MODELED has empty or missing time coord. "
                f"sizes={dict(modeled.sizes)} coords={list(modeled.coords)}"
            )

        if obs_var not in obs.data_vars:
            raise KeyError(f"{obs_var} not found in obs dataset. vars={list(obs.data_vars)}")

        if modeled_var not in modeled.data_vars:
            raise KeyError(f"{modeled_var} not found in modeled dataset. vars={list(modeled.data_vars)}")

        # -----------------------------
        # align times by day
        # -----------------------------
        obs = obs.assign_coords(time=obs.time.dt.floor("D"))
        modeled = modeled.assign_coords(time=modeled.time.dt.floor("D"))

        d1 = obs.time.values
        d2 = modeled.time.values
        intersection = np.intersect1d(d1, d2)

        if intersection.size == 0:
            obs_info = f"len={d1.size}"
            mod_info = f"len={d2.size}"

            if d1.size:
                obs_info += f" range=[{d1[0]}..{d1[-1]}]"
            if d2.size:
                mod_info += f" range=[{d2[0]}..{d2[-1]}]"

            raise RuntimeError(
                f"No overlapping daily timesteps after flooring. "
                f"obs({obs_info}), modeled({mod_info})"
            )

        obs = obs.sel(time=intersection)
        modeled = modeled.sel(time=intersection)

        dayofyear = obs["time.dayofyear"]

        # -----------------------------
        # coordinate names
        # -----------------------------
        lat_name = _coord_name(modeled, ["lat", "latitude", "y"])
        lon_name = _coord_name(modeled, ["lon", "longitude", "x"])

        lat_vals = modeled[lat_name].values
        lon_vals = modeled[lon_name].values

        # -----------------------------
        # initialize output
        # -----------------------------
        mapped_data = np.zeros(
            shape=(intersection.shape[0], lat_vals.shape[0], lon_vals.shape[0]),
            dtype=np.float32
        )

        # -----------------------------
        # loop through each day of year
        # -----------------------------
        for day in np.unique(dayofyear.values):
            dayrange = (np.arange(day - self.pool, day + self.pool + 1) + 366) % 366 + 1
            days = np.isin(dayofyear.values, dayrange)

            subobs = obs.loc[dict(time=days)]
            submodeled = modeled.loc[dict(time=days)]

            sub_curr_day_rows = np.where(day == subobs["time.dayofyear"].values)[0]
            curr_day_rows = np.where(day == obs["time.dayofyear"].values)[0]

            train_idx = np.where(subobs["time.year"] <= self.max_train_year)[0]
            if train_idx.size == 0:
                continue
            train_num = train_idx[-1]

            jobs = []
            for lat in lat_vals:
                X_lat = subobs.sel(
                    {lat_name: lat, lon_name: lon_vals},
                    method="nearest"
                )[obs_var].values

                Y_lat = submodeled.sel(
                    {lat_name: lat, lon_name: lon_vals}
                )[modeled_var].values

                jobs.append(delayed(mapper)(X_lat, Y_lat, train_num, self.step))

            day_mapped = np.asarray(Parallel(n_jobs=njobs)(jobs))[:, sub_curr_day_rows]
            day_mapped = np.swapaxes(day_mapped, 0, 1)
            mapped_data[curr_day_rows, :, :] = day_mapped.astype(np.float32, copy=False)

        # -----------------------------
        # build output dataset
        # -----------------------------
        dr = xray.DataArray(
            mapped_data,
            coords=[obs["time"].values, lat_vals, lon_vals],
            dims=["time", lat_name, lon_name],
            name="bias_corrected",
        )

        dr.attrs["gridtype"] = "latlon"

        ds = xray.Dataset({"bias_corrected": dr})

        # Align only to modeled precip grid/time
        template = modeled[[modeled_var]]
        ds = ds.reindex_like(template)

        # Explicitly copy coordinate metadata so CDO sees lon/lat, not generic coords
        for cname in [lat_name, lon_name]:
          if cname in modeled.coords:
            ds[cname].attrs = modeled[cname].attrs.copy()

        if "time" in modeled.coords:
          ds["time"].attrs = modeled["time"].attrs.copy()
        
        
        
        
        
        
        return ds
'''