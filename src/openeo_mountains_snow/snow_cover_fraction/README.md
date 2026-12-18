# scf — Step 1: snow cover fraction

Computes snow cover fraction (0–100 %) from Sentinel-2 using representative pixels.
The Landsat variant (work in progress) lives in `extras/landsat/`.

Final output codes are **215** for glaciers, **210** for water, **205** for clouds,
and **255** for other nodata. Overlap priority is missing source data, clouds,
water, then glaciers. Cloud shadows remain eligible for SCF estimation with
OmniCloudMask; the SCL fallback uses the configured `cloud_values`.

The final codes are assigned by openEO `mask` processes **after** the classifier
UDF and SCF cleaning. The separate masks are preserved as input bands;
`source_valid` is computed from the original spectral data before excluding
clouds and water. Masked classifier inputs therefore do not turn detected clouds
or water into source nodata. The Sentinel-2 builder rejects missing mask bands
before submission. Restart the notebook kernel after changing package code.

The glacier mask is read from the external STAC configured by
`glacier_mask.stac_url` and `glacier_mask.band` (mask value 1 means glacier).
Set the URL to null to disable it. Glacier pixels remain eligible for sun
training and are excluded from shadow training, matching SnowFLAKES. The glacier
code is applied only after classification.

Before assigning output codes, SCF is cleaned using the SnowFLAKES rules:

- Values below 10% become zero.
- On non-glacier shadow pixels, values below 50% become zero when
  `0 < blue - NIR < 0.06`.
- On non-glacier sun pixels, values below 50% become zero when SWIR is above
  0.2 or green reflectance is below 0.15.

The thresholds are strict; SCF of exactly 50% is retained. Cleaning preserves
nodata and thematic codes and does not change training labels.

| File | Role |
|------|------|
| `snow_cover_fraction.py` | Client code. `snow_cover_fraction_cube()` builds the cube; `run_openeo()` is the Hydra entry point. |
| `udfs/representative_pixels.py` | UDF run on the backend. |
| `udp/snow_cover_fraction_udp.py` | Builds the UDP and writes `udp/sentinel2_snow_cover_fraction.json`. |

- **Config:** `../conf/config.yaml` + `../conf/experiment/*.yaml` (Hydra).
- **AOI default:** `../senales_wgs84.geojson`.
- **Run:** `python -m openeo_mountains_snow.snow_cover_fraction.snow_cover_fraction +experiment=andes_snow_cover_fraction`
