# /// script
# dependencies = [
#   "pygam==0.12.0",
#   "scipy<1.17",
# ]
# ///
"""PoC A: install pygam on the backend, train a LogisticGAM on this chunk and predict snow probability.

Features: NDSI, NDVI. Label: SCL 11 (snow) = 1, SCL 4/5 (vegetation / bare) = 0.
"""
import numpy as np
import xarray as xr
from openeo.udf import inspect


def features(cube):
    b = {n: cube.sel(bands=n).values.astype(float) for n in ["B03", "B04", "B08", "B11", "SCL"]}
    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = (b["B03"] - b["B11"]) / (b["B03"] + b["B11"])
        ndvi = (b["B08"] - b["B04"]) / (b["B08"] + b["B04"])
    label = np.where(b["SCL"] == 11, 1.0, np.where(np.isin(b["SCL"], [4, 5]), 0.0, np.nan))
    return np.stack([ndsi, ndvi], axis=-1), label


def apply_datacube(cube: xr.DataArray, context: dict) -> xr.DataArray:
    import pygam
    import scipy

    x, label = features(cube)
    valid = np.isfinite(x).all(axis=-1)
    train = np.flatnonzero(valid & np.isfinite(label))
    prob = np.full(label.shape, np.nan)
    classes = np.unique(label.ravel()[train])
    if classes.size == 2:
        rng = np.random.default_rng(0)
        idx = rng.choice(train, min(int(context.get("n_samples", 2000)), train.size), replace=False)
        gam = pygam.LogisticGAM(pygam.s(0) + pygam.s(1)).fit(x.reshape(-1, 2)[idx], label.ravel()[idx])
        prob[valid] = gam.predict_proba(x[valid])
        accuracy = gam.accuracy(x.reshape(-1, 2)[train], label.ravel()[train])
    else:
        accuracy = None
    inspect(message=f"pygam_poc train_predict: pygam {pygam.__version__}, scipy {scipy.__version__}, "
                    f"chunk {dict(cube.sizes)}, {int((~valid).sum())} invalid px (padding?), "
                    f"classes {classes.tolist()}, {train.size} labelled px, accuracy {accuracy}")
    out = cube.isel(bands=slice(0, 1)).copy(data=prob[:, None].astype(np.float32))
    return out.assign_coords(bands=["snow_probability"])
