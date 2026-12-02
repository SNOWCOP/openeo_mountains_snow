#%%
"""Visualise how tiling changes the OmniCloudMask result.

The exported ONNX model (the one CDSE `predict_onnx` uses) works on fixed 512x512 tiles and normalises each band
per tile. This script downloads that model, runs it locally on 512 tile grids shifted by different offsets, and
shows which pixels change class. Pixels that flip when only the tile grid moves are tiling artefacts, not port errors.

Needs `pip install omnicloudmask onnxruntime` and `tmp/ocm_parity.nc` (made by compare_cdse_vs_local.py).
"""

import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import xarray as xr
from omnicloudmask import predict_from_array

TMP = Path.cwd() / "tmp"
NC = TMP / "ocm_parity.nc"
ONNX_URL = "https://s3.waw3-1.cloudferro.com/project_dependencies/snowcop/omnicloudmask_v4.onnx"
ONNX = TMP / "omnicloudmask_v4.onnx"
TILE = 512  # fixed input size of the exported model
NODATA = 255
T_INDEX = 0  # date index in the NetCDF; try 0 (cloudy), 7 (cloudy), 4 (clear)
OFFSETS = [(0, 0), (128, 0), (0, 128), (128, 128), (256, 256)]  # (rows, cols) shift of the tile grid

#%% Download the model once and open it with onnxruntime

TMP.mkdir(exist_ok=True)
if not ONNX.exists():
    urllib.request.urlretrieve(ONNX_URL, ONNX)
sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
print(ONNX, f"{ONNX.stat().st_size / 1e6:.0f} MB", sess.get_inputs()[0].shape)


def onnx_tiled(arr, oy=0, ox=0):
    """Run the ONNX per 512x512 tile on a grid whose origin is shifted by (oy, ox) px. Zero padding = nodata."""
    _, h, w = arr.shape
    ny, nx = -(-(h + oy) // TILE), -(-(w + ox) // TILE)
    canvas = np.zeros((3, ny * TILE, nx * TILE), np.float32)
    canvas[:, oy:oy + h, ox:ox + w] = arr
    out = np.full(canvas.shape[1:], NODATA, np.uint8)
    for ty in range(ny):
        for tx in range(nx):
            sl = (slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE))
            tile = canvas[(slice(None),) + sl]
            if tile.any():
                out[sl] = sess.run(None, {"input": tile[None]})[0][0, 0]
    return out[oy:oy + h, ox:ox + w]


def grid_lines(ax, oy, ox, shape):
    """Draw the 512 tile borders that fall inside the scene."""
    for y in range(TILE - oy, shape[0], TILE):
        ax.axhline(y - 0.5, color="red", lw=1)
    for x in range(TILE - ox, shape[1], TILE):
        ax.axvline(x - 0.5, color="red", lw=1)


#%% Load one date and run: CDSE (stored), omnicloudmask library, local ONNX on shifted grids

ds = xr.open_dataset(NC)
arr = np.nan_to_num(np.stack([ds[b].isel(t=T_INDEX).values for b in ("B04", "B03", "B8A")]), nan=0.0).astype(np.float32)
cdse = ds.ocm.isel(t=T_INDEX).values.astype(np.uint8)
valid = (cdse != NODATA) & arr.any(axis=0)
date = str(ds.t.values[T_INDEX])[:10]

library = np.asarray(predict_from_array(arr, patch_size=TILE, patch_overlap=0, inference_device="cpu",
                                        model_version=4, no_data_value=0)).squeeze(0)
onnx = {o: onnx_tiled(arr, *o) for o in OFFSETS}


def agree(a, b):
    return 100 * float((a[valid] == b[valid]).mean())


print(f"{date}: valid pixels {int(valid.sum())}")
print(f"  library (394 px patches) vs CDSE:      {agree(library, cdse):.2f}%")
for o, m in onnx.items():
    print(f"  local ONNX, grid offset {o} vs CDSE:  {agree(m, cdse):.2f}%   vs ONNX offset (0, 0): {agree(m, onnx[(0, 0)]):.2f}%")

#%% Figure 1: local ONNX (offset 0,0) against CDSE and against the library

base = onnx[(0, 0)]
rgb = np.clip(np.moveaxis(arr, 0, -1) / 10000, 0, 1)
panels = [
    ("RGB-ish (B04, B03, B8A)", rgb, {}),
    ("CDSE predict_onnx", cdse, dict(vmin=0, vmax=3, cmap="viridis")),
    ("Local ONNX, one 512 tile", base, dict(vmin=0, vmax=3, cmap="viridis")),
    (f"ONNX local vs CDSE ({100 - agree(base, cdse):.2f}% differ)", np.ma.masked_where(~valid, base != cdse), dict(vmin=0, vmax=1, cmap="Reds")),
    (f"Library vs CDSE ({100 - agree(library, cdse):.2f}% differ)", np.ma.masked_where(~valid, library != cdse), dict(vmin=0, vmax=1, cmap="Reds")),
]
fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
for ax, (title, img, kw) in zip(axes, panels):
    ax.imshow(img, **kw)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
fig.suptitle(date)
plt.tight_layout()
plt.show()

#%% Figure 2: impact of moving the tile grid. Red lines = tile borders, colour = pixels that differ from offset (0, 0)

fig, axes = plt.subplots(1, len(OFFSETS), figsize=(5 * len(OFFSETS), 5))
for ax, (o, m) in zip(axes, onnx.items()):
    ax.imshow(np.ma.masked_where(~valid, m != base), vmin=0, vmax=1, cmap="Reds")
    grid_lines(ax, *o, arr.shape[1:])
    ax.set_title(f"grid offset {o}\n{100 - agree(m, base):.2f}% differ from (0, 0)", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()

#%% Figure 3: pixels that are unstable under tiling (class depends on grid) vs where CDSE differs from ONNX

stack = np.stack(list(onnx.values()))
unstable = (stack != stack[0]).any(axis=0) & valid
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
ax1.imshow(np.ma.masked_where(~valid, unstable), cmap="Reds", vmin=0, vmax=1)
ax1.set_title(f"Class changes with grid offset: {100 * unstable.sum() / valid.sum():.2f}% of pixels", fontsize=9)
ax2.imshow(np.ma.masked_where(~valid, base != cdse), cmap="Reds", vmin=0, vmax=1)
ax2.set_title("Local ONNX (0, 0) vs CDSE", fontsize=9)
both = (base != cdse) & valid
ax3.bar(["differs from CDSE", "of which tiling-unstable"], [both.sum(), (both & unstable).sum()])
ax3.set_title("Share of CDSE differences explained by tiling-unstable pixels", fontsize=9)
for ax in (ax1, ax2):
    ax.axis("off")
plt.tight_layout()
plt.show()

# %%
