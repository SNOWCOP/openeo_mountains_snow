# %% [markdown]
# Local pygam proof of concept: GAM gap filling of the SCA reconstruction (original dailyHR_SCA `run_gam`).
#
# The reconstruction (tmp/tutorial/sca, daily) still has pixels = 205 (no information). The GAM
# predicts them from six features per pixel and date, as in the original / the parked UDF
# (gam-gapfill-full: snow_cover_area/udfs/gam_gap_fill_udf.py):
#   SCA          LR (500 m) snow cover fraction of the date, averaged over the area  (linear term)
#   CP           conditional probability of snow for the pixel's LR SCF range (0.5 if unknown)
#   ndsi_before / ndsi_after / ndvi_before / ndvi_after   last / next clear Sentinel-2 observation
# Training: random pixels on clear dates (< 2 % cloud) of the reconstruction, label snow / 100.
# Validation: held-out dates. Deviation from the original: fixed lam, one tile = the whole AOI.
#
# Inputs (tmp/tutorial): sca, snow (job results, downloaded once), modis_scf, cp_occ (.nc), l2a (downloaded once).
# Needs the .venv with pygam (pip install pygam==0.12.0 "scipy<1.17").

# %% Parameters
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
TUTORIAL = ROOT / "tmp" / "tutorial"
EXTENT = {"west": 393500.0, "south": 6281500.0, "east": 395000.0, "north": 6283000.0, "crs": "EPSG:32719"}
PERIOD = ["2023-09-01", "2024-03-01"]
CLOUD, NO_DATA, SNOW = 205, 255, 100
LR_SIZE = 500          # MODIS pixel size (m)
NV_THRES = 40          # max invalid HR px per LR px for the HR SCF
MODIS_CLOUD_THRES = 95
CP_OCCUR_THRES = 10
CLOUD_THRES = 2        # % cloud for a training date
N_SAMPLES = 1000       # training pixels per date
LAM = 0.6
SCF_RANGES = [(lo, lo + 10) for lo in range(0, 100, 10)]
FEATURES = ["SCA", "CP", "ndsi_before", "ndsi_after", "ndvi_before", "ndvi_after"]


def job_id(name):
    href = next(iter(json.loads((TUTORIAL / name / "job-results.json").read_text())["assets"].values()))["href"]
    return re.search(r"batch_jobs/(j-[0-9a-f]+)/", href).group(1)


# %% Download once (skipped when the files exist)
import openeo

connection = None
for name in ("snow", "sca"):
    if not list((TUTORIAL / name).glob("*.tif")):
        connection = connection or openeo.connect("https://openeo.dataspace.copernicus.eu/").authenticate_oidc()
        connection.job(job_id(name)).get_results().download_files(TUTORIAL / name)

if not (TUTORIAL / "l2a" / "openEO.nc").exists():
    connection = connection or openeo.connect("https://openeo.dataspace.copernicus.eu/").authenticate_oidc()
    (TUTORIAL / "l2a").mkdir(exist_ok=True)
    connection.load_collection(
        "SENTINEL2_L2A", spatial_extent=EXTENT, temporal_extent=PERIOD, bands=["B03", "B04", "B08", "B11"],
    ).resample_spatial(resolution=20, method="near").execute_batch(TUTORIAL / "l2a" / "openEO.nc", title="l2a for pygam poc")

# %% Load everything on the SCA grid and daily time axis
import numpy as np
import pandas as pd
import rasterio
import xarray as xr


def read_tifs(name):
    paths = sorted((TUTORIAL / name).glob("openEO_*.tif"))
    arrays = []
    for path in paths:
        with rasterio.open(path) as src:
            arrays.append(src.read(1))
    xs = np.array(src.xy(0, np.arange(src.width))[0])
    ys = np.array(src.xy(np.arange(src.height), 0)[1])
    dates = [pd.Timestamp(p.stem.split("_")[1].rstrip("Z")) for p in paths]
    return xr.DataArray(np.stack(arrays), dims=("t", "y", "x"), coords={"t": dates, "x": xs, "y": ys})


sca, snow = read_tifs("sca"), read_tifs("snow")   # reconstruction (daily, 0/100/205/255), S2 snow map (S2 dates)
dates, T = sca.t.values, sca.sizes["t"]
grid = dict(x=sca.x, y=sca.y)

l2a = xr.open_dataset(TUTORIAL / "l2a" / "openEO.nc")[["B03", "B04", "B08", "B11"]].astype(float)
l2a = l2a.sel(t=snow.t, method="nearest", tolerance=pd.Timedelta("1D")).interp(**grid, method="nearest")
l2a["t"] = snow.t
with np.errstate(divide="ignore", invalid="ignore"):
    ndsi_s2 = ((l2a.B03 - l2a.B11) / (l2a.B03 + l2a.B11)).where(snow.isin([0, SNOW]))   # NaN unless S2 snow map is 0/100
    ndvi_s2 = ((l2a.B08 - l2a.B04) / (l2a.B08 + l2a.B04)).where(snow.isin([0, SNOW]))
ndsi = ndsi_s2.reindex(t=sca.t).values   # NaN on days without a clear S2 observation
ndvi = ndvi_s2.reindex(t=sca.t).values

modis = xr.open_dataset(TUTORIAL / "modis_scf" / "openEO.nc")["scf"].interp(**grid, method="nearest").reindex(t=sca.t).values
cp_occ = xr.open_dataset(TUTORIAL / "cp_occ" / "openEO.nc")
cp = np.stack([cp_occ[f"cp_scf_{lo}_{hi}"].values for lo, hi in SCF_RANGES]).astype(float)
occ = np.stack([cp_occ[f"occ_scf_{lo}_{hi}"].values for lo, hi in SCF_RANGES]).astype(float)
snow_sca = np.nan_to_num(sca.values.astype(float), nan=NO_DATA)
print("days", T, "| S2 clear days", int(np.isfinite(ndsi).any(axis=(1, 2)).sum()), "| unknown px-days", int((snow_sca == CLOUD).sum()))


# %% Features (port of gam_gap_fill_udf.features; kept in sync with the parked UDF)
def lr_labels(y, x, lr_size):
    iy = np.unique(np.floor(np.asarray(y) / lr_size), return_inverse=True)[1].ravel()
    ix = np.unique(np.floor(np.asarray(x) / lr_size), return_inverse=True)[1].ravel()
    nbx = ix.max() + 1
    return iy[:, None] * nbx + ix[None, :], int((iy.max() + 1) * nbx)


def block_sum(values, labels, n):
    return np.bincount(labels.ravel(), weights=values.ravel().astype(float), minlength=n)


def lr_scf(snow_d, modis_d, labels, n):
    size = np.bincount(labels.ravel(), minlength=n).astype(float)
    valid = snow_d <= SNOW
    total = block_sum(np.where(valid, snow_d, 0), labels, n)
    nv = size - block_sum(valid, labels, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        hr = np.where(nv < NV_THRES, total / (size - nv), NO_DATA)
    m_valid = np.isfinite(modis_d) & (modis_d <= SNOW)
    cloudy = block_sum(np.isfinite(modis_d) & (modis_d > SNOW), labels, n) > 0
    mean = block_sum(np.where(m_valid, modis_d, 0), labels, n) / size
    lr = np.where(block_sum(m_valid, labels, n) == size, mean, np.where(cloudy, CLOUD, NO_DATA))
    observed = lr != NO_DATA
    if observed.any() and (lr[observed] == CLOUD).mean() * 100 > MODIS_CLOUD_THRES:
        lr[observed] = CLOUD
    return np.where(hr != NO_DATA, hr, lr)


def pixel_cp(lr2hr):
    out = np.full(lr2hr.shape, 0.5)
    for i, (lo, hi) in enumerate(SCF_RANGES):
        use = ((lr2hr >= lo) if i == 0 else (lr2hr > lo)) & (lr2hr <= hi) & (occ[i] > CP_OCCUR_THRES) & np.isfinite(cp[i])
        out[use] = cp[i][use]
    return out


def ffill(a):
    idx = np.where(np.isfinite(a), np.arange(a.shape[0]).reshape(-1, *[1] * (a.ndim - 1)), 0)
    return np.take_along_axis(a, np.maximum.accumulate(idx, axis=0), axis=0)


def before(a):
    out = np.full_like(a, np.nan)
    out[1:] = ffill(a)[:-1]
    return out


def after(a):
    return before(a[::-1])[::-1]


labels, n_lr = lr_labels(sca.y.values, sca.x.values, LR_SIZE)
lr = np.stack([lr_scf(snow_sca[i], modis[i], labels, n_lr) for i in range(T)])
lr_ok = (lr >= 0) & (lr <= SNOW)
with np.errstate(divide="ignore", invalid="ignore"):
    sca_mean = np.where(lr_ok, lr, 0).sum(axis=1) / lr_ok.sum(axis=1)
feats = {
    "SCA": np.broadcast_to(sca_mean[:, None, None], snow_sca.shape),
    "CP": np.stack([pixel_cp(lr[i][labels]) for i in range(T)]),
    "ndsi_before": before(ndsi), "ndsi_after": after(ndsi),
    "ndvi_before": before(ndvi), "ndvi_after": after(ndvi),
}
X = np.stack([feats[k] for k in FEATURES], axis=-1)
print("feature coverage (share of px-days finite):", {k: round(float(np.isfinite(feats[k]).mean()), 2) for k in FEATURES})

# %% Train on clear dates (original create_training_set), validate on held-out dates
from pygam import LogisticGAM, l, s

area = (snow_sca != NO_DATA).sum(axis=(1, 2))
cloud = (snow_sca == CLOUD).sum(axis=(1, 2)) * 100 / np.maximum(area, 1)
clear_days = [i for i in range(1, T - 1) if area[i] > 0 and cloud[i] < CLOUD_THRES]
print("cloud % per day (min/median/max):", cloud[area > 0].min().round(1), np.median(cloud[area > 0]).round(1), cloud[area > 0].max().round(1))
if len(clear_days) < 3:   # tutorial AOI is small/cloudy: fall back to the least cloudy days
    order = [i for i in np.argsort(cloud) if 1 <= i < T - 1 and area[i] > 0]
    clear_days = sorted(order[:max(6, len(order) // 10)])
    print(f"WARNING: <3 days below {CLOUD_THRES}% cloud; using the {len(clear_days)} least cloudy days (max {cloud[clear_days].max():.1f}%)")
rng = np.random.default_rng(0)
rng.shuffle(clear_days)
cut = max(1, len(clear_days) * 2 // 3)
train_days, test_days = sorted(clear_days[:cut]), sorted(clear_days[cut:])


def samples(days):
    rows = []
    for i in days:
        cand = np.flatnonzero((snow_sca[i] <= SNOW).ravel() & np.isfinite(X[i].reshape(-1, len(FEATURES))).all(axis=-1))
        if cand.size == 0:
            continue
        pick = rng.choice(cand, min(N_SAMPLES, cand.size), replace=False)
        rows.append((X[i].reshape(-1, len(FEATURES))[pick], snow_sca[i].ravel()[pick] / SNOW))
    if not rows:
        raise RuntimeError("no training pixels: no day has finite features on non-cloud pixels (check ndsi/ndvi coverage printed above)")
    return np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])


x_tr, y_tr = samples(train_days)
print(f"clear days {len(clear_days)} (train {len(train_days)}, test {len(test_days)}) | training px {len(y_tr)}")
terms = l(0, lam=LAM) + s(1, lam=LAM) + s(2, lam=LAM) + s(3, lam=LAM) + s(4, lam=LAM) + s(5, lam=LAM)
gam = LogisticGAM(terms).fit(x_tr, y_tr)
if test_days:
    x_te, y_te = samples(test_days)
    print(f"held-out days: accuracy {gam.accuracy(x_te, y_te):.3f} (n={len(y_te)}, snow share {y_te.mean():.2f})")

# %% Fill the unknown (205) pixels
fill = (snow_sca == CLOUD) & np.isfinite(X).all(axis=-1)
prob = np.full(snow_sca.shape, np.nan)
prob[fill] = gam.predict_proba(X[fill])
filled = snow_sca.copy()
filled[fill] = gam.predict(X[fill]) * SNOW
print(f"unknown px-days {int((snow_sca == CLOUD).sum())} | filled {int(fill.sum())} ({fill.sum() / max((snow_sca == CLOUD).sum(), 1):.0%})")

# %% Plot 1: how the sparse signal is filled, per pixel (reconstruction 205 gaps -> GAM)
import matplotlib.pyplot as plt

unk_count = (snow_sca == CLOUD).sum(axis=0)
snow_known = np.where(snow_sca <= SNOW, snow_sca / SNOW, np.nan)
mixed = np.nanstd(snow_known, axis=0) > 0
score = np.where(mixed, fill.sum(axis=0), -1)
picks = np.dstack(np.unravel_index(np.argsort(score.ravel())[::-1][:4], score.shape))[0]
fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.6 * len(picks)), sharex=True)
for ax, (r, c) in zip(np.atleast_1d(axes), picks):
    ax.plot(dates, snow_known[:, r, c], ".-", color="tab:blue", lw=1, label="reconstruction (0/1, known)")
    f = fill[:, r, c]
    ax.scatter(dates[f], prob[f, r, c], marker="D", facecolors="none", edgecolors="tab:red", s=30, label="GAM probability (was 205)")
    clear = np.isfinite(ndsi[:, r, c])
    ax.scatter(dates[clear], np.full(clear.sum(), -0.12), marker="|", color="k", s=40, label="clear S2 observation")
    ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax.set_ylim(-0.2, 1.05)
    ax.set_ylabel(f"px ({r},{c})")
    ax.text(0.01, 0.92, f"{int(f.sum())} of {int(unk_count[r, c])} unknown filled", transform=ax.transAxes, fontsize=8, va="top")
np.atleast_1d(axes)[0].legend(ncol=3, fontsize=8, loc="lower right")
fig.tight_layout()

# %% Plot 2: time x pixel, before and after the GAM fill (pixels sorted by mean snow)
import matplotlib.dates as mdates

after_f = np.where(filled <= SNOW, filled / SNOW, np.nan).reshape(T, -1)
before_f = snow_known.reshape(T, -1)
order = np.argsort(np.nan_to_num(np.nanmean(before_f, axis=0), nan=0.5))
ext = [mdates.date2num(dates[0]), mdates.date2num(dates[-1]), 0, len(order)]
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True)
for ax, (title, arr) in zip(axes, [("reconstruction (205 = gap)", before_f), ("+ GAM fill", after_f)]):
    ax.imshow(arr[:, order].T, aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    ax.set_title(f"{title}: {np.isfinite(arr).mean():.0%} of pixel-days have a value", fontsize=9, loc="left")
    ax.set_ylabel("pixels")
axes[-1].xaxis_date()
fig.tight_layout()

# %% Plot 3: AOI mean snow fraction and coverage before / after the fill
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
a1.plot(dates, np.nanmean(before_f, axis=1), color="grey", label="reconstruction, known px")
a1.plot(dates, np.nanmean(after_f, axis=1), color="tab:red", label="+ GAM fill")
a1.plot(dates, sca_mean / SNOW, "--", color="tab:green", lw=0.8, label="LR SCF (SCA feature)")
a1.set_ylabel("mean snow fraction")
a1.legend(fontsize=8)
a2.plot(dates, np.isfinite(before_f).mean(axis=1), color="grey", label="known before")
a2.plot(dates, np.isfinite(after_f).mean(axis=1), color="tab:red", label="known after GAM")
a2.set_ylabel("share of pixels with a value")
a2.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% SWE with and without the GAM fill (production SWE UDF, same meteo)
import sys

sys.path.insert(0, str(ROOT / "src"))
from openeo_mountains_snow.snow_water_equivalent.udfs.snow_water_equivalent_udf import apply_datacube

meteo_ds = xr.open_dataset(TUTORIAL / "meteo" / "openEO.nc")
print("meteo variables:", list(meteo_ds.data_vars))


def meteo_band(name):
    return meteo_ds[name].interp(**grid, method="nearest").reindex(t=sca.t, method="nearest").values.astype(np.float32)


ta, pr, sw = (meteo_band(n) for n in ["temperature_downscaled", "precipitation", "shortwave-radiation-flux-downscaled"])
print("meteo means (expect ~-1.8 C, ~2.9 mm, ~286 W/m2):", float(np.nanmean(ta)), float(np.nanmean(pr)), float(np.nanmean(sw)))


def run_swe(sca_arr, basin=None):
    known = np.where(sca_arr <= SNOW, sca_arr, np.nan)
    if basin is None:
        basin = np.nanmean(known.reshape(T, -1), axis=1)
    basin_sca = {str(d)[:10]: float(v) for d, v in zip(dates, basin) if np.isfinite(v)}
    cube = xr.DataArray(
        np.stack([np.where(sca_arr == NO_DATA, np.nan, sca_arr), ta, pr, sw], axis=1).astype(np.float32),
        dims=("t", "bands", "y", "x"),
        coords={"t": sca.t.values, "bands": ["sca", "ta", "pr", "sw"], "x": sca.x.values, "y": sca.y.values})
    return apply_datacube(cube, {"basin_sca": basin_sca, "hydrological_year_start": "04-01"}).isel(bands=0).values


swe_raw, swe_gam = run_swe(snow_sca), run_swe(filled)
both = np.isfinite(swe_raw) & np.isfinite(swe_gam)
diff = swe_gam - swe_raw
print(f"SWE px-days valid: raw {int(np.isfinite(swe_raw).sum())}, with GAM {int(np.isfinite(swe_gam).sum())}")
print(f"on shared px-days: mean |diff| {np.abs(diff[both]).mean():.2f} mm, changed {np.mean(diff[both] != 0):.1%}, "
      f"max |diff| {np.abs(diff[both]).max():.0f} mm")
print(f"final-date AOI mean SWE: raw {np.nanmean(swe_raw[-1]):.1f} mm, GAM {np.nanmean(swe_gam[-1]):.1f} mm")

fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
a1.plot(dates, np.nanmean(swe_raw.reshape(T, -1), axis=1), color="grey", label="SWE, SCA forward-filled (current)")
a1.plot(dates, np.nanmean(swe_gam.reshape(T, -1), axis=1), color="tab:red", label="SWE, SCA GAM-filled")
a1.set_ylabel("AOI mean SWE (mm)")
a1.legend(fontsize=8)
a2.plot(dates, np.nanmean(np.where(both, diff, np.nan).reshape(T, -1), axis=1), color="tab:purple")
a2.axhline(0, color="k", lw=0.5)
a2.set_ylabel("mean diff GAM - raw (mm)")
a3.plot(dates, np.isfinite(swe_raw).mean(axis=(1, 2)), color="grey", label="raw")
a3.plot(dates, np.isfinite(swe_gam).mean(axis=(1, 2)), color="tab:red", label="GAM")
a3.set_ylabel("share of px with SWE")
a3.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% Reduce the remaining gaps: diagnosis, temporal consistency, partial-feature GAMs, SWE carried through gaps
from collections import Counter

# 1. Why are pixel-days still unknown after the full GAM?
unknown0 = snow_sca == CLOUD
fin = np.isfinite(X)
why = Counter(tuple(n for j, n in enumerate(FEATURES) if not fin[..., j][i, r, c])
              for i, r, c in zip(*np.nonzero(unknown0 & ~fin.all(axis=-1))))
print("unknown px-days:", int(unknown0.sum()), "| GAM-fillable:", int(fill.sum()),
      "| blocked by missing features:", sum(why.values()))
for missing, count in why.most_common(6):
    print(f"  {count:7d}  missing {missing}")

# 2. Temporal consistency: a gap between two equal known states takes that state
known = np.where(snow_sca <= SNOW, snow_sca, np.nan)
prev_k, next_k = ffill(known), ffill(known[::-1])[::-1]
tc = unknown0 & np.isfinite(prev_k) & np.isfinite(next_k) & (prev_k == next_k)
stage1 = snow_sca.copy()
stage1[tc] = prev_k[tc]
both_gam = tc & fill
print(f"temporal consistency fills {int(tc.sum())} px-days; where the GAM also predicts, agreement "
      f"{np.mean(filled[both_gam] == stage1[both_gam]):.1%} (n={int(both_gam.sum())})")

# 3. Full GAM, then partial-feature GAMs for what is left
stage2 = stage1.copy()
f2 = (stage2 == CLOUD) & fin.all(axis=-1)
if f2.any():
    stage2[f2] = gam.predict(X[f2]) * SNOW

SUBSETS = {
    "no_before": ["SCA", "CP", "ndsi_after", "ndvi_after"],
    "no_after": ["SCA", "CP", "ndsi_before", "ndvi_before"],
    "sca_cp": ["SCA", "CP"],
}


def sub_samples(days, idx):
    xs, ys = [], []
    for i in days:
        xi = X[i].reshape(-1, len(FEATURES))[:, idx]
        cand = np.flatnonzero((snow_sca[i] <= SNOW).ravel() & np.isfinite(xi).all(axis=-1))
        if cand.size:
            pick = rng.choice(cand, min(N_SAMPLES, cand.size), replace=False)
            xs.append(xi[pick])
            ys.append(snow_sca[i].ravel()[pick] / SNOW)
    return (np.concatenate(xs), np.concatenate(ys)) if xs else (np.empty((0, len(idx))), np.empty(0))


stage3, stage_cov, sub_gams = stage2.copy(), {}, {}
for name, cols in SUBSETS.items():
    idx = [FEATURES.index(c) for c in cols]
    x_s, y_s = sub_samples(train_days, idx)
    if len(y_s) < 100:
        print(f"{name}: skipped, only {len(y_s)} training px")
        continue
    terms_s = l(0, lam=LAM)
    for j in range(1, len(idx)):
        terms_s = terms_s + s(j, lam=LAM)
    g = LogisticGAM(terms_s).fit(x_s, y_s)
    sub_gams[name] = (g, idx)
    x_t, y_t = sub_samples(test_days, idx)
    acc = f"{g.accuracy(x_t, y_t):.3f}" if len(y_t) else "n/a"
    xf = X[..., idx]
    use = (stage3 == CLOUD) & np.isfinite(xf).all(axis=-1)
    if use.any():
        stage3[use] = g.predict(xf[use]) * SNOW
    print(f"{name:10s} {cols}: held-out accuracy {acc}, filled {int(use.sum())} px-days")

stages = {"raw": snow_sca, "+ temporal consistency": stage1, "+ full GAM": stage2, "+ partial GAMs": stage3}
cov = pd.DataFrame({k: pd.Series((v <= SNOW).mean(axis=(1, 2)), index=dates) for k, v in stages.items()})
print("\nshare of pixels with a snow state, by month:")
print(cov.groupby(cov.index.to_period("M")).mean().round(3))
print("still unknown px-days:", int((stage3 == CLOUD).sum()), "of", int(unknown0.sum()))

# 4. SWE: carry the snowpack through the remaining gaps instead of masking them
def carried(a):
    k = ffill(np.where(a <= SNOW, a, np.nan))
    k = ffill(k[::-1])[::-1]
    return np.nan_to_num(k, nan=NO_DATA)


swe_s3 = run_swe(stage3)
swe_carry = run_swe(carried(stage3))
shared = np.isfinite(swe_s3) & np.isfinite(swe_carry)
print(f"\nSWE share: raw {np.isfinite(swe_raw).mean():.1%} | full GAM {np.isfinite(swe_gam).mean():.1%} | "
      f"all fills {np.isfinite(swe_s3).mean():.1%} | + carried through gaps {np.isfinite(swe_carry).mean():.1%}")
print(f"carry vs masked on shared px-days: mean |diff| {np.abs(swe_carry - swe_s3)[shared].mean():.2f} mm")
extra = np.isfinite(swe_carry) & ~np.isfinite(swe_s3)
print(f"carried-only px-days: {int(extra.sum())}, mean SWE there {np.nanmean(swe_carry[extra]):.1f} mm")

fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for lab, arr, col in [("raw", swe_raw, "grey"), ("full GAM", swe_gam, "tab:orange"),
                      ("all fills", swe_s3, "tab:red"), ("+ carried", swe_carry, "tab:blue")]:
    a1.plot(dates, np.isfinite(arr).mean(axis=(1, 2)), color=col, label=lab)
    a2.plot(dates, np.nanmean(arr.reshape(T, -1), axis=1), color=col, label=lab)
a1.set_ylabel("share of px with SWE")
a1.legend(fontsize=8)
a2.set_ylabel("AOI mean SWE (mm)")
fig.tight_layout()
plt.show()

# %% Ablation: hide known SCA in 15-day windows around the largest snow changes, refill, compare with the truth
SNOW_FRAC = np.nanmean(np.where(snow_sca <= SNOW, snow_sca / SNOW, np.nan).reshape(T, -1), axis=1)
print(f"snow fraction of the known AOI: min {np.nanmin(SNOW_FRAC):.2f} max {np.nanmax(SNOW_FRAC):.2f} "
      f"| days with >5% snow: {int((SNOW_FRAC > 0.05).sum())} of {T}")
WIN = 15
change = np.abs(np.nan_to_num(SNOW_FRAC[WIN:] - SNOW_FRAC[:-WIN]))
starts = []
for s0 in np.argsort(change)[::-1]:
    if all(abs(s0 - o) >= WIN for o in starts):
        starts.append(int(s0))
    if len(starts) == 4:
        break
win_days = sorted({d for s0 in starts for d in range(s0, s0 + WIN)})
rng_h = np.random.default_rng(1)
H = (snow_sca <= SNOW) & np.isin(np.arange(T), win_days)[:, None, None] & (rng_h.random(snow_sca.shape) < 0.8)
snow_h = snow_sca.copy()
snow_h[H] = CLOUD
print(f"hidden px-days: {int(H.sum())} in windows starting at {[str(dates[s0])[:10] for s0 in starts]}")

# refit without the hidden days so no label of a hidden day is seen in training
train_h = [d for d in train_days if d not in set(win_days)]
gam_h = LogisticGAM(terms).fit(*samples(train_h))
sub_h = {}
for name, (g0, idx_s) in sub_gams.items():
    x_s, y_s = sub_samples(train_h, idx_s)
    t_s = l(0, lam=LAM)
    for j in range(1, len(idx_s)):
        t_s = t_s + s(j, lam=LAM)
    sub_h[name] = (LogisticGAM(t_s).fit(x_s, y_s), idx_s)
print(f"refit on {len(train_h)} of {len(train_days)} training dates")

basin_truth = np.nanmean(np.where(snow_sca <= SNOW, snow_sca, np.nan).reshape(T, -1), axis=1)
swe_truth = run_swe(snow_sca, basin_truth)   # same basin series for every variant: isolates the SCA fill


def pipeline(a, use_tc, use_full, use_partial):
    out = a.copy()
    if use_tc:
        k = np.where(out <= SNOW, out, np.nan)
        p, n = ffill(k), ffill(k[::-1])[::-1]
        m = (out == CLOUD) & np.isfinite(p) & np.isfinite(n) & (p == n)
        out[m] = p[m]
    if use_full:
        m = (out == CLOUD) & np.isfinite(X).all(axis=-1)
        if m.any():
            out[m] = gam_h.predict(X[m]) * SNOW
    if use_partial:
        for g_s, idx_s in sub_h.values():
            xs_ = X[..., idx_s]
            m = (out == CLOUD) & np.isfinite(xs_).all(axis=-1)
            if m.any():
                out[m] = g_s.predict(xs_[m]) * SNOW
    return out


VARIANTS = {
    "no fill (carry only)": (False, False, False),
    "temporal consistency": (True, False, False),
    "full GAM": (False, True, False),
    "TC + full GAM": (True, True, False),
    "full GAM + partial GAMs": (False, True, True),
    "TC + full + partial": (True, True, True),
}
truth_ok = np.isfinite(swe_truth)
rows = []
for label, flags in VARIANTS.items():
    st = pipeline(snow_h, *flags)
    filled_h = H & (st <= SNOW)
    eff = carried(st)   # what the SWE model effectively sees
    swe_v = run_swe(eff, basin_truth)
    err = (swe_v - swe_truth)[truth_ok & np.isfinite(swe_v)]
    rows.append({
        "variant": label,
        "hidden filled": filled_h.sum() / H.sum(),
        "acc on filled": (st[filled_h] == snow_sca[filled_h]).mean() if filled_h.any() else np.nan,
        "effective acc": (eff[H] == snow_sca[H]).mean(),
        "SWE MAE mm": np.abs(err).mean(),
        "SWE bias mm": err.mean(),
        "final AOI SWE mm": np.nanmean(swe_v[-1]),
    })
ablation = pd.DataFrame(rows).set_index("variant")
print(f"truth final AOI SWE: {np.nanmean(swe_truth[-1]):.1f} mm, peak AOI mean SWE {np.nanmax(np.nanmean(swe_truth.reshape(T, -1), axis=1)):.1f} mm")
print(ablation.round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, col in zip(axes, ["hidden filled", "effective acc", "SWE MAE mm"]):
    ablation[col].plot.barh(ax=ax, color="tab:blue")
    ax.set_title(col, fontsize=9)
    ax.invert_yaxis()
axes[1].set_yticklabels([])
axes[2].set_yticklabels([])
fig.tight_layout()
plt.show()

# %% Where do the fills matter? Accuracy on hidden pixels split by whether the state changes across the gap
kh = np.where(snow_h <= SNOW, snow_h, np.nan)
prev_h, next_h = ffill(kh), ffill(kh[::-1])[::-1]
has_both = H & np.isfinite(prev_h) & np.isfinite(next_h)
groups = {"state unchanged (prev == next)": has_both & (prev_h == next_h),
          "state changes (prev != next)": has_both & (prev_h != next_h)}
truth = snow_sca


def predictors():
    yield "carry last state", prev_h
    yield "next known state", next_h
    out = np.full(snow_sca.shape, np.nan)
    m = np.isfinite(X).all(axis=-1)
    out[m] = gam_h.predict(X[m]) * SNOW
    yield "full GAM", out
    for name, (g_s, idx_s) in sub_h.items():
        xs_ = X[..., idx_s]
        out = np.full(snow_sca.shape, np.nan)
        m = np.isfinite(xs_).all(axis=-1)
        out[m] = g_s.predict(xs_[m]) * SNOW
        yield f"GAM {name}", out


rows = []
for gname, mask in groups.items():
    row = {"group": gname, "n px-days": int(mask.sum()), "snow share": float((truth[mask] == SNOW).mean()) if mask.any() else np.nan}
    for pname, pred in predictors():
        ok = mask & np.isfinite(pred)
        row[pname] = float((pred[ok] == truth[ok]).mean()) if ok.any() else np.nan
        row[pname + " cover"] = float(ok.sum() / max(mask.sum(), 1))
    rows.append(row)
print(pd.DataFrame(rows).set_index("group").round(3).T.to_string())
