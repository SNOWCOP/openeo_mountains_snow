# %% [markdown]
# pygam proof of concept on CDSE openEO. Run the cells top to bottom (interactive window).
#
# A. Train and predict inside one UDF: does `pygam` install via the inline `# /// script`
#    dependencies, and does a LogisticGAM fit/predict on a backend chunk?
# B. Train on the client, upload the zipped pickle to `MODEL_URL`, predict in a UDF that gets the
#    model through the `udf-dependency-archives` job option. Same predictions as locally?
#
# Data: tutorial AOI (Echaurren Norte, 1.5 x 1.5 km), one month of Sentinel-2 L2A at 20 m.
# Features NDSI, NDVI; label SCL 11 (snow) vs 4/5 (vegetation / bare). Pass/fail is in the job
# logs (lines starting with "pygam_poc") and in the comparison cell.

# %% Parameters
from pathlib import Path

EXTENT = {"west": 393500.0, "south": 6281500.0, "east": 395000.0, "north": 6283000.0, "crs": "EPSG:32719"}
PERIOD = ["2023-09-01", "2023-10-01"]
MODEL_URL = "https://s3.waw3-1.cloudferro.com/project_dependencies/snowcop/pygam_poc_model.zip"  # upload target
HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
OUT_DIR = HERE / "build"
OUT_DIR.mkdir(exist_ok=True)
BANDS = ["B03", "B04", "B08", "B11", "SCL"]
NEIGHBORHOOD = [{"dimension": d, "value": 128, "unit": "px"} for d in ("x", "y")]  # AOI is 75 px: one chunk, padded by the backend (logged)
JOB_OPTIONS = {"executor-memoryOverhead": "2G"}

# %% Connect and input cube
import importlib.util
import pickle
import zipfile

import numpy as np
import openeo
import xarray as xr

connection = openeo.connect("https://openeo.dataspace.copernicus.eu/").authenticate_oidc()
cube = connection.load_collection(
    "SENTINEL2_L2A", spatial_extent=EXTENT, temporal_extent=PERIOD, bands=BANDS,
).resample_spatial(resolution=20, method="near")


def logs(job, prefix="pygam_poc"):
    for entry in job.logs():
        if prefix in entry.message or entry.level == "error":
            print(entry.level, entry.message[:500])


# %% A: train + predict inside openEO
udf_a = openeo.UDF.from_file(HERE / "train_predict_udf.py", context={"n_samples": 2000})
job_a = cube.apply_neighborhood(udf_a, size=NEIGHBORHOOD, overlap=[]).execute_batch(
    OUT_DIR / "a_train_predict.nc", title="pygam_poc_train_predict", job_options=JOB_OPTIONS)
logs(job_a)
a = xr.open_dataset(OUT_DIR / "a_train_predict.nc")["snow_probability"]
print("A: finite probabilities", int(np.isfinite(a).sum()), "of", a.size)

# %% B1: download the inputs, train locally, save the zip
cube.execute_batch(OUT_DIR / "inputs.nc", title="pygam_poc_inputs", job_options=JOB_OPTIONS)
inputs = xr.open_dataset(OUT_DIR / "inputs.nc")[BANDS].to_array("bands").transpose("t", "bands", "y", "x")

spec = importlib.util.spec_from_file_location("train_predict_udf", HERE / "train_predict_udf.py")
udf_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(udf_module)
x, label = udf_module.features(inputs)
train = np.flatnonzero(np.isfinite(x).all(axis=-1) & np.isfinite(label))
idx = np.random.default_rng(0).choice(train, min(2000, train.size), replace=False)

from pygam import LogisticGAM, s  # noqa: E402

gam = LogisticGAM(s(0) + s(1)).fit(x.reshape(-1, 2)[idx], label.ravel()[idx])
print("B: local accuracy", gam.accuracy(x.reshape(-1, 2)[train], label.ravel()[train]))
with zipfile.ZipFile(OUT_DIR / "pygam_poc_model.zip", "w") as z:
    z.writestr("gam_model.pkl", pickle.dumps(gam))
print("Upload", OUT_DIR / "pygam_poc_model.zip", "to", MODEL_URL)

# %% B2: predict in openEO with the uploaded model (run after the upload)
udf_b = openeo.UDF.from_file(HERE / "predict_udf.py", context={"model_path": "tmp/gam/gam_model.pkl"})
job_b = cube.filter_bands(BANDS[:4]).apply_neighborhood(udf_b, size=NEIGHBORHOOD, overlap=[]).execute_batch(
    OUT_DIR / "b_predict.nc", title="pygam_poc_predict",
    job_options={**JOB_OPTIONS, "udf-dependency-archives": [f"{MODEL_URL}#tmp/gam"]})
logs(job_b)

# %% B3: compare with the local prediction
b = xr.open_dataset(OUT_DIR / "b_predict.nc")["snow_probability"].transpose("t", "y", "x").values
valid = np.isfinite(x).all(axis=-1)
local = np.full(valid.shape, np.nan)
local[valid] = gam.predict_proba(x[valid])
print("B: max |openEO - local|", np.nanmax(np.abs(b - local)), "; NaN match", np.array_equal(np.isnan(b), np.isnan(local)))
