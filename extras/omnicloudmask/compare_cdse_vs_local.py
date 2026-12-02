#%%
"""Compare the CDSE `predict_onnx` OmniCloudMask output with the plain (non-ONNX) `omnicloudmask` library run locally.

Needs `pip install omnicloudmask` locally. Works on one NetCDF with B04, B03, B8A and the CDSE class raster `ocm`.
If the file is missing it is produced by a CDSE batch job (small Senales AOI).
"""

from pathlib import Path

import numpy as np
import openeo
import pandas as pd
import xarray as xr
from omnicloudmask import predict_from_array

MODEL_URL = "https://s3.waw3-1.cloudferro.com/project_dependencies/snowcop/omnicloudmask_v4.json"
AOI = {"west": 10.80, "south": 46.70, "east": 10.85, "north": 46.74, "crs": "EPSG:4326"}
TIME_PERIOD = ["2025-06-01", "2025-06-20"]
NC = Path.cwd() / "tmp" / "ocm_parity.nc"
NODATA = 255

#%% Fetch B04/B03/B8A and the CDSE OCM classes once

if not NC.exists():
    conn = openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()
    l1c = conn.load_collection("SENTINEL2_L1C", spatial_extent=AOI, temporal_extent=TIME_PERIOD,
                               bands=["B04", "B03", "B8A"])
    l1c = l1c.process("convert_data_type", data=l1c, data_type="float32")
    ocm = (l1c.process("predict_onnx", data=l1c, model=MODEL_URL)
           .reduce_dimension(dimension="bands", reducer=lambda x: x.array_element(0))
           .add_dimension(name="bands", label="ocm", type="bands"))
    NC.parent.mkdir(exist_ok=True)
    l1c.merge_cubes(ocm).execute_batch(str(NC), title="OmniCloudMask CDSE vs local")

#%% Run the library on the same pixels, per date, without patch overlap (like predict_onnx)



#%% Plot one date: RGB, local mask, CDSE mask, and difference

ds = xr.open_dataset(NC)
i = 0
arr = np.nan_to_num(
    np.stack([ds[b].isel(t=i).values for b in ("B04", "B03", "B8A")]),
    nan=0.0,
).astype(np.float32)
local = np.asarray(predict_from_array(
    arr,
    patch_size=512,
    patch_overlap=0,
    inference_device="cpu",
    model_version=4,
    no_data_value=0,
)).squeeze(axis=0)
cdse = ds.ocm.isel(t=i).values

valid = cdse != NODATA
mismatch = np.ma.masked_where(~valid, cdse != local)
agreement_pct = 100 * np.count_nonzero(valid & (cdse == local)) / np.count_nonzero(valid)

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 4, figsize=(24, 5))
(ax_rgb, ax_local, ax_cdse, ax_diff) = axes
rgb = np.moveaxis(arr, 0, -1)
ax_rgb.imshow(np.clip(rgb / 10000, 0, 1))
ax_rgb.set_title(str(ds.t.values[i])[:10])
ax_rgb.axis("off")

ax_local.imshow(local, vmin=0, vmax=3, cmap="viridis")
ax_local.set_title("Local OmniCloudMask")
ax_local.axis("off")

ax_cdse.imshow(cdse, vmin=0, vmax=3, cmap="viridis")
ax_cdse.set_title("CDSE OmniCloudMask")
ax_cdse.axis("off")

ax_diff.imshow(mismatch, vmin=0, vmax=1, cmap="Reds")
ax_diff.set_title(f"Mismatch (agreement {agreement_pct:.1f}%)")
ax_diff.axis("off")
plt.tight_layout()
plt.show()
