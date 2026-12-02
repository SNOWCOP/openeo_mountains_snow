from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

from openeo_mountains_snow.config import REPRESENTATIVE_PIXELS_UDF
from openeo_mountains_snow.snow_cover_fraction.udfs import representative_pixels as rp

SPECTRAL = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B08", "B11", "B12"]
FEATURES = SPECTRAL + ["local_solar_incidence_angle", "diff_B_NIR"]


def training_cube():
    rng = np.random.default_rng(42)
    shape = (2, 48, 64)
    snow = np.indices(shape)[2] % 2 == 0
    green = np.where(snow, rng.uniform(0.65, 0.95, shape), rng.uniform(0.1, 0.4, shape))
    swir = np.where(snow, rng.uniform(0.03, 0.1, shape), rng.uniform(0.25, 0.45, shape))
    angles = np.broadcast_to(np.repeat([10., 30., 55., 90.], 16), shape)
    shadow = np.zeros(shape)
    shadow[:, 12:36, 25:39] = 1
    green = np.where((shadow == 1) & ~snow, rng.uniform(0.01, 0.05, shape), green)
    bands = {
        "B03": green,
        "B11": swir,
        "diff_B_NIR": np.where(snow, 0.2, 0.01),
        "NDSI": np.where(snow, rng.uniform(0.75, 0.95, shape), rng.uniform(-0.15, 0.15, shape)),
        "NDWI": np.zeros(shape),
        "shadow_mask": shadow,
        "local_solar_incidence_angle": angles,
    }
    return xr.DataArray(
        np.stack(list(bands.values())), dims=("bands", "t", "y", "x"),
        coords={"bands": list(bands)},
    )


def test_classification_trains_on_snow_and_snowfree_labels():
    cube = training_cube()
    for band in ["B02", "B04", "B05", "B06", "B07", "B8A", "B08", "B12"]:
        cube = xr.concat([cube, cube.sel(bands=["B03"]).assign_coords(bands=[band])], dim="bands")
    cube.loc[{"bands": "B02", "t": 0, "y": 0, "x": 0}] = np.nan
    context = {"total_samples": 240, "training_seed": 7}
    with patch.object(rp, "inspect"):
        labels = rp.apply_datacube(cube, context).sel(bands="B03").values
    spectral = cube.sel(bands=SPECTRAL).values
    features = np.concatenate([spectral, np.cos(np.deg2rad(cube.sel(bands=["local_solar_incidence_angle"]).values)),
                               cube.sel(bands=["diff_B_NIR"]).values])
    predicted = np.full(labels.shape[1:], 50.0)
    with patch.object(rp, "inspect"), patch.object(
        rp, "model_training_svm", return_value=(None, "normalizer", "svm", None)
    ) as train, patch.object(rp, "classify", return_value=predicted) as classify:
        result = rp.apply_datacube(cube, {**context, "classify": True})
    assert train.call_count == 1  # one SVM for all scenes of the month
    for arg, label in zip(train.call_args.args, (1, 2)):
        pooled = np.concatenate([features[:, t][:, labels[t] == label].T for t in range(2)])
        np.testing.assert_array_equal(arg, pooled)  # all labelled pixels, SnowFLAKES feature set
    assert classify.call_count == 2
    for t, classify_call in enumerate(classify.call_args_list):
        np.testing.assert_array_equal(classify_call.args[1], np.all(np.isfinite(features[:, t]), axis=0))
    np.testing.assert_array_equal(result.sel(bands="B03").values, np.stack([predicted, predicted]))


def test_scene_without_snow_is_classified_with_month_model():
    labels = np.zeros((2, 4, 4))
    labels[0, 0, :2] = 1
    labels[1, 2, :2] = 2  # scene 0 has no snow-free samples, scene 1 no snow samples
    cube = xr.DataArray(np.ones((2, 12, 4, 4)), dims=("t", "bands", "y", "x"), coords={"bands": FEATURES})
    with patch.object(rp, "model_training_svm", return_value=(None, "n", "svm", None)) as train, \
            patch.object(rp, "classify", return_value=np.zeros((4, 4))) as classify:
        result = rp.classify_scenes(cube, labels)
    train.assert_called_once()
    assert classify.call_count == 2
    assert not np.any(result == 255)


@pytest.mark.parametrize("label, expected", [(1, 100), (2, 0)])
def test_single_class_chunk_is_fully_that_class(label, expected):
    """Fully snow-covered (or snow-free) AOI: no SVM, clear pixels get 100 (or 0), masked stay 255."""
    labels = np.zeros((1, 4, 4))
    labels[0, 0, :2] = label
    bands = np.ones((1, 12, 4, 4))
    bands[0, 0, 3, 3] = np.nan  # cloud-masked pixel
    cube = xr.DataArray(bands, dims=("t", "bands", "y", "x"), coords={"bands": FEATURES})
    with patch.object(rp, "model_training_svm") as train:
        result = rp.classify_scenes(cube, labels)
    train.assert_not_called()
    assert result[0, 3, 3] == 255
    result[0, 3, 3] = expected
    assert np.all(result == expected)


def test_classification_uses_available_bands_only():
    """Landsat-like input without red-edge bands still trains on the bands present."""
    cube = training_cube()
    for band in ["B02", "B04", "B08"]:
        cube = xr.concat([cube, cube.sel(bands=["B03"]).assign_coords(bands=[band])], dim="bands")
    with patch.object(rp, "inspect"), patch.object(
        rp, "model_training_svm", return_value=(None, "normalizer", "svm", None)
    ) as train, patch.object(rp, "classify", return_value=np.zeros((48, 64))):
        rp.apply_datacube(cube, {"total_samples": 240, "training_seed": 7, "classify": True})
    assert train.call_args.args[0].shape[1] == 5 + 2  # bands present + cos(SIA), diff_B_NIR


def test_sun_rules_match_original_threshold_conditions():
    cube = training_cube()
    eligible = cube.sel(bands="shadow_mask").values == 0
    eligible[:, :5] = False
    medians = [0.75, 0.25, 0.07, 0.35]
    with patch.object(rp, "define_threshold", return_value=np.array([0.2, 0.7])), patch.object(
        rp, "fit_distribution_and_median",
        side_effect=[{"fitted_median": median} for median in medians],
    ):
        snow, snowfree = rp.get_pixels_sun(
            *(cube.sel(bands=b).values for b in ("NDSI", "NDWI", "B03", "B11")), eligible
        )
    green = cube.sel(bands="B03").values
    swir = cube.sel(bands="B11").values
    ndsi = cube.sel(bands="NDSI").values
    ndwi = cube.sel(bands="NDWI").values
    np.testing.assert_array_equal(
        snow, eligible & (ndwi < 0.1) & (ndsi > 0.7) & (green > 0.75) & (swir < 0.07)
    )
    np.testing.assert_array_equal(
        snowfree, eligible & (ndsi < 0.2) & (green < 0.25) & (swir > 0.35)
    )


def test_sampling_covers_sun_angles_and_preserves_shadow_labels():
    cube = training_cube()
    before = cube.copy(deep=True)
    context = {"total_samples": 240, "training_seed": 7}
    with patch.object(rp, "inspect"):
        result = rp.apply_datacube(cube, context)
        repeated = rp.apply_datacube(cube, context)
    xr.testing.assert_identical(cube, before)
    xr.testing.assert_identical(result, repeated)
    labels = result.sel(bands="B03").values
    shadow = cube.sel(bands="shadow_mask").values == 1
    angles = cube.sel(bands="local_solar_incidence_angle").values
    assert set(np.unique(labels)) == {0, 1, 2}
    assert np.any(labels[shadow] == 1)
    assert np.any(labels[shadow] == 2)
    for angle in [10, 30, 55, 90]:
        selected = labels[(angles == angle) & ~shadow]
        assert np.any(selected == 1), f"No sunlit snow samples at {angle}"
        assert np.any(selected == 2), f"No sunlit snow-free samples at {angle}"
    # Boundary erosion excludes the outer three rows/columns.
    assert not np.any(labels[:, :3])
    assert not np.any(labels[:, :, :3])


def test_glacier_pixels_are_eligible_for_sun_training_only():
    cube = training_cube()
    baseline = rp.apply_datacube(cube, {"total_samples": 240, "training_seed": 7})
    glacier = np.zeros(cube.sel(bands="B03").shape)
    glacier[:, 12:36, 25:32] = 1
    glacier[:, 5:10, 5:20] = 1
    cube = xr.concat([cube, xr.DataArray(glacier, dims=("t", "y", "x")).expand_dims(bands=["glacier"])], dim="bands")
    with patch.object(rp, "inspect"):
        labels = rp.apply_datacube(cube, {"total_samples": 240, "training_seed": 7}).sel(bands="B03").values
    shadow = cube.sel(bands="shadow_mask").values == 1
    assert not np.any(labels[(glacier == 1) & shadow])
    sun = (glacier == 1) & ~shadow
    assert np.any(labels[sun] > 0)
    np.testing.assert_array_equal(labels[sun], baseline.sel(bands="B03").values[sun])
    assert np.any(labels[shadow & (glacier == 0)] > 0)


@pytest.mark.parametrize("squeeze_time", [False, True])
def test_final_output_codes_and_overlap_priority(squeeze_time):
    cube = training_cube().isel(t=[0])
    shape = cube.sel(bands="B03").shape
    for band in ("glacier", "water_mask", "cloud_mask", "source_valid"):
        mask = np.zeros(shape)
        if band == "source_valid":
            mask[:] = 1
            mask[0, 0, 4] = 0
        else:
            start = {"glacier": 1, "water_mask": 2, "cloud_mask": 3}[band]
            mask[0, 0, start:5] = 1
        cube = xr.concat([cube, xr.DataArray(mask, dims=("t", "y", "x")).expand_dims(bands=[band])], dim="bands")
    predicted = np.full(shape, 9.0)
    predicted[0, 0, 5] = 255  # no model result / other nodata
    if squeeze_time:
        cube = cube.isel(t=0, drop=True)
    with patch.object(rp, "classify_scenes", return_value=predicted):
        result = rp.apply_datacube(cube, {"classify": True}).sel(bands="B03").values
    np.testing.assert_array_equal(result.reshape(shape)[0, 0, :6], [0, 215, 210, 205, 255, 255])


@pytest.mark.parametrize("scf, shadow, diff, green, swir, glacier, expected", [
    (9, 0, 0.1, 0.5, 0.1, 0, 0),
    (9, 0, 0.1, 0.5, 0.1, 1, 0),
    (10, 0, 0.1, 0.5, 0.1, 0, 10),
    (49, 1, 0.03, 0.5, 0.1, 0, 0),
    (49, 1, 0, 0.5, 0.1, 0, 49),
    (49, 1, 0.06, 0.5, 0.1, 0, 49),
    (49, 1, 0.03, 0.5, 0.1, 1, 49),
    (49, 0, 0.1, 0.5, 0.21, 0, 0),
    (49, 0, 0.1, 0.14, 0.1, 0, 0),
    (49, 0, 0.1, 0.15, 0.2, 0, 49),
    (49, 0, 0.1, 0.14, 0.21, 1, 49),
    (49, 1, 0.1, 0.14, 0.21, 0, 49),
    (50, 0, 0.1, 0.14, 0.21, 0, 50),
    (50, 1, 0.03, 0.14, 0.21, 0, 50),
    (100, 0, 0.1, 0.14, 0.21, 0, 100),
    *[(code, 0, 0.03, 0.14, 0.21, 0, code) for code in (205, 210, 215, 255, np.nan)],
])
def test_scf_cleaning_rules_and_boundaries(make_cube, scf, shadow, diff, green, swir, glacier, expected):
    cube = make_cube({name: np.full((1, 1, 1), value) for name, value in {
        "shadow_mask": shadow, "diff_B_NIR": diff, "B03": green,
        "B11": swir, "glacier": glacier,
    }.items()})
    values = np.full((1, 1, 1), scf, dtype=float)
    before = values.copy()
    np.testing.assert_equal(rp.clean_scf(cube, values), np.full_like(values, expected))
    np.testing.assert_equal(values, before)
    if glacier == 0:
        np.testing.assert_equal(rp.clean_scf(cube.drop_sel(bands="glacier"), values),
                                np.full_like(values, expected))


def test_empty_and_missing_scenes():
    cube = training_cube()
    empty = np.zeros(cube.sel(bands="B03").shape, dtype=bool)
    with patch.object(rp, "define_threshold") as threshold:
        snow, snowfree = rp.get_pixels_sun(
            *(cube.sel(bands=b).values for b in ("NDSI", "NDWI", "B03", "B11")), empty
        )
    threshold.assert_not_called()
    assert not np.any(snow | snowfree)
    cube[:] = np.nan
    with patch.object(rp, "inspect"), np.errstate(invalid="raise"):
        result = rp.apply_datacube(cube, {})
    assert not np.any(result.values)


def test_failed_distribution_fits_use_default_median():
    values = np.zeros((5, 5))
    result = rp.fit_distribution_and_median(values, np.ones_like(values, dtype=bool), default_median=0.6)
    assert not result["fit_success"]
    assert result["fitted_median"] == 0.6


def test_distribution_fit_recovers_median():
    values = np.random.default_rng(0).normal(0.6, 0.05, (40, 40))
    result = rp.fit_distribution_and_median(values, np.ones_like(values, dtype=bool))
    assert result["fit_success"]
    assert result["fitted_median"] == pytest.approx(0.6, abs=0.01)


def test_udf_file_runs_on_backend_cube_layout(run_udf):
    cube = training_cube().transpose("t", "bands", "y", "x")
    result = run_udf(REPRESENTATIVE_PIXELS_UDF, cube, {"total_samples": 240, "training_seed": 7})
    assert result.dims == cube.dims
    assert list(result.bands.values) == ["B03"]


def test_single_date_chunk_without_time_dimension():
    """The backend can drop `t` for a one-date chunk; the result must keep that layout."""
    cube = training_cube()
    with patch.object(rp, "inspect"):
        with_t = rp.apply_datacube(cube.isel(t=[0]), {"total_samples": 240, "training_seed": 7})
        no_t = rp.apply_datacube(cube.isel(t=0, drop=True), {"total_samples": 240, "training_seed": 7})
    assert "t" not in no_t.dims
    np.testing.assert_array_equal(no_t.values, with_t.isel(t=0).values)
