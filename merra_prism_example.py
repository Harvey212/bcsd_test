# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import time
import argparse
import numpy as np
import xarray as xr

from bias_correct import BiasCorrectDaily, convert_to_float32


def to_nan_fill(da, threshold=1e20):
    """Convert huge fill values (e.g. 1e36) to NaN."""
    return da.where(da < threshold)


parser = argparse.ArgumentParser()
parser.add_argument("fobserved", help="Observed file on modeled grid")
parser.add_argument("fmodeled", help="Modeled file")
parser.add_argument("var1", help="Observed variable name, e.g. pr")
parser.add_argument("var2", help="Modeled variable name, e.g. tp")
parser.add_argument("ofile", help="Output bias-corrected file")
parser.add_argument("--njobs", default=1, type=int, help="Number of parallel jobs")
args = vars(parser.parse_args())

# -----------------------------
# Load observed
# -----------------------------
obs_data = xr.open_dataset(args["fobserved"])
obs_data.load()

if args["var1"] not in obs_data.data_vars:
    raise KeyError(f"{args['var1']} not found in observed file. vars={list(obs_data.data_vars)}")

# turn huge fills into NaN, then replace remaining NaN with 0 for precip
obs_data[args["var1"]] = to_nan_fill(obs_data[args["var1"]])
obs_data[args["var1"]] = obs_data[args["var1"]].fillna(0.0)

obs_data = convert_to_float32(obs_data)

if "time" not in obs_data.coords or obs_data.sizes.get("time", 0) == 0:
    raise RuntimeError(f"Observed file has empty/missing time. sizes={dict(obs_data.sizes)}")

# -----------------------------
# Load modeled
# -----------------------------
modeled_data = xr.open_dataset(args["fmodeled"])
modeled_data.load()

if args["var2"] not in modeled_data.data_vars:
    raise KeyError(f"{args['var2']} not found in modeled file. vars={list(modeled_data.data_vars)}")

if "time_bnds" in modeled_data:
    del modeled_data["time_bnds"]

# Fix the known 11:00 vs 12:00 mismatch
modeled_data = modeled_data.assign_coords(
    time=modeled_data.time + np.timedelta64(1, "h")
)

# precip: replace NaN with 0 as well
modeled_data[args["var2"]] = modeled_data[args["var2"]].fillna(0.0)

modeled_data = convert_to_float32(modeled_data)

if "time" not in modeled_data.coords or modeled_data.sizes.get("time", 0) == 0:
    raise RuntimeError(f"Modeled file has empty/missing time. sizes={dict(modeled_data.sizes)}")

# -----------------------------
# Run BC
# -----------------------------
t0 = time.time()
bc = BiasCorrectDaily(max_train_year=2001, pool=2)

corrected = bc.bias_correction(
    obs_data,
    modeled_data,
    args["var1"],
    args["var2"],
    njobs=args["njobs"],
)

#

# Write in CDO-friendly format
corrected.to_netcdf(args["ofile"], format="NETCDF3_64BIT")

print(f"Wrote {args['ofile']} in {time.time() - t0:.2f} s")
