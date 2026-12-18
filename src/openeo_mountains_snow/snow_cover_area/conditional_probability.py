"""Conditional probability of high-resolution snow given low-resolution MODIS snow cover fraction.

Single implementation used by both `main.py` and `extras/upscaling/pipeline.py`.
"""

import openeo
from openeo import DataCube
from openeo.processes import gt, if_, is_nan, array_create

from openeo_mountains_snow.config import (
    CLOUD_VALUE, DELTA, EPSILON, INVALID_PIXEL_THRESHOLD, INVALID_VALUE,
    MODIS_RESOLUTION, MODIS_SNOW_BAND, MODIS_STAC_URL, PIXEL_RATIO, RESOLUTION, utm_epsg,
)
from openeo_mountains_snow.snow_cover_area.snow_map import create_mask


def get_snow_cover_fraction_ranges(delta, epsilon):
    """Map buffered range keys like "0_20" to base (lower, upper) SCF intervals."""
    ranges = {}
    for lower in range(0, 100, delta):
        upper = lower + delta
        ranges[f"{max(0, lower - epsilon)}_{min(100, upper + epsilon)}"] = (lower, upper)
    return ranges


def low_resolution_snow_cover_fraction(
    connection: openeo.Connection,
    valid_and_snow_mask: DataCube,
    temporal_extent: list[str],
    spatial_extent: dict,
) -> DataCube:
    """Aggregate the high-resolution snow mask to the 500 m LR grid as SCF (0-100)."""
    average = valid_and_snow_mask.resample_spatial(
        resolution=MODIS_RESOLUTION, projection=utm_epsg(spatial_extent), method="average")

    def to_scf(bands):
        valid = bands["valid"]
        scf = 100.0 * bands["snow"] / valid
        scf = if_(is_nan(scf), CLOUD_VALUE, scf)
        invalid_pixels = (1 - valid) * PIXEL_RATIO**2
        return if_(invalid_pixels > INVALID_PIXEL_THRESHOLD - 0.5, INVALID_VALUE, scf)  # 0.5: float tolerance

    return (average.apply_dimension(dimension="bands", process=to_scf)
            .rename_labels(dimension="bands", target=["scf"]))


def compute_snow_cover_fraction_range_masks(
    connection: openeo.Connection,
    snow: DataCube,
    modis_temporal_extent: list[str],
    spatial_extent: dict,
) -> tuple[DataCube, list[str]]:
    """Per-range binary masks of a coarse snow fraction, merged with `valid`/`snow` bands.

    The coarse fraction is the high-resolution `snow` map (0/100/205) averaged onto the MODIS
    grid. It is an input for conditional probability, not the step-1 snow cover fraction product.
    """
    valid_and_snow_mask = create_mask(snow)
    scf_low_res = low_resolution_snow_cover_fraction(
        connection, valid_and_snow_mask, modis_temporal_extent, spatial_extent
    )

    ranges = get_snow_cover_fraction_ranges(DELTA, EPSILON)

    def to_range_bands(scf):
        masks = []
        for key in ranges:
            lower, upper = (int(v) for v in key.split("_"))
            above = scf >= lower if lower == 0 else scf > lower
            masks.append(above.and_(scf <= upper) * 1.0)
        return array_create(masks)

    labels = [f"scf_{lower}_{upper}" for lower, upper in ranges.values()]
    range_masks = (scf_low_res.apply_dimension(to_range_bands, dimension="bands")
                   .rename_labels(dimension="bands", target=labels)
                   .resample_spatial(resolution=RESOLUTION, projection=utm_epsg(spatial_extent), method="near")
                   .resample_cube_spatial(snow))
    return range_masks.merge_cubes(valid_and_snow_mask), labels


def compute_conditional_probability(all_masks: DataCube, labels: list[str]) -> DataCube:
    """One cube with bands `cp_<label>`, `snow_sum_<label>` and `occ_<label>` per SCF range.

    Single branch (no merges), so the expensive `all_masks` chain is evaluated once:
    cp = sum_t(range & snow) / sum_t(range).
    """
    def in_range_and_snow(d):
        return array_create([d[label] * d["snow"] for label in labels] + [d[label] for label in labels])

    sums = (all_masks.apply_dimension(dimension="bands", process=in_range_and_snow)
            .rename_labels(dimension="bands", target=[f"snow_sum_{b}" for b in labels] + [f"occ_{b}" for b in labels])
            .reduce_dimension(reducer="sum", dimension="t"))

    def with_probability(d):
        return array_create([d[f"snow_sum_{b}"] / d[f"occ_{b}"] for b in labels]
                            + [d[f"snow_sum_{b}"] for b in labels] + [d[f"occ_{b}"] for b in labels])

    return sums.apply_dimension(dimension="bands", process=with_probability).rename_labels(
        dimension="bands",
        target=[f"cp_{b}" for b in labels] + [f"snow_sum_{b}" for b in labels] + [f"occ_{b}" for b in labels])


def create_modis_snow_cover_fraction_cube(
    connection: openeo.Connection,
    temporal_extent: list[str],
    spatial_extent: dict,
) -> DataCube:
    """MODIS SCF band `scf`: 0-100 valid, CLOUD_VALUE for cloud/water/no-data."""
    modis = connection.load_stac(
        url=MODIS_STAC_URL,
        temporal_extent=temporal_extent,
        spatial_extent=spatial_extent,
        bands=[MODIS_SNOW_BAND],
    )

    def clean(pixel):
        #TODO double check this
        ndsi = pixel.array_element(index=0)
        # MOD10A1 NDSI_Snow_Cover: 0-100 = NDSI*100; >100 = flags (cloud, night, water, fill...).
        # NDSI -> fractional snow cover (Salomonson & Appel 2004), clipped to 0-100.
        scf = (-1.0 + 1.45 * ndsi).clip(0, 100)
        return if_(gt(ndsi, 100), CLOUD_VALUE, scf)

    return (modis.apply(clean)
            .resample_spatial(resolution=RESOLUTION, projection=utm_epsg(spatial_extent), method="near")
            .rename_labels(dimension="bands", target=["scf"]))
