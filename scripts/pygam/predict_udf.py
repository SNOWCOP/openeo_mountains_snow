# /// script
# dependencies = [
#   "pygam==0.12.0",
#   "scipy<1.17",
# ]
# ///
"""PoC B: predict snow probability with a LogisticGAM trained on the client.

The pickled model comes from the job option udf-dependency-archives ("<zip url>#tmp/gam").
Same features as train_predict_udf.py. Only load models you trained yourself: unpickling runs code.
"""
import os
import pickle

import numpy as np
import xarray as xr
from openeo.udf import inspect


def features(cube):
    b = {n: cube.sel(bands=n).values.astype(float) for n in ["B03", "B04", "B08", "B11"]}
    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = (b["B03"] - b["B11"]) / (b["B03"] + b["B11"])
        ndvi = (b["B08"] - b["B04"]) / (b["B08"] + b["B04"])
    return np.stack([ndsi, ndvi], axis=-1)


def apply_datacube(cube: xr.DataArray, context: dict) -> xr.DataArray:
    import pygam
    import scipy

    path = context.get("model_path", "tmp/gam/gam_model.pkl")
    folder = os.path.dirname(path)
    inspect(message=f"pygam_poc predict: pygam {pygam.__version__}, scipy {scipy.__version__}, cwd {os.getcwd()}, "
                    f"{folder}: {os.listdir(folder) if os.path.isdir(folder) else 'missing'}")
    with open(path, "rb") as f:
        gam = pickle.load(f)
    x = features(cube)
    valid = np.isfinite(x).all(axis=-1)
    prob = np.full(valid.shape, np.nan)
    prob[valid] = gam.predict_proba(x[valid])
    inspect(message=f"pygam_poc predict: chunk {dict(cube.sizes)}, {int((~valid).sum())} invalid px (padding?)")
    out = cube.isel(bands=slice(0, 1)).copy(data=prob[:, None].astype(np.float32))
    return out.assign_coords(bands=["snow_probability"])
