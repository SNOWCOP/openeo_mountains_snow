"""DEM slope/aspect, local solar incidence angle and terrain shadow (openEO process graphs)."""

import math

from openeo import UDF
from openeo.api.process import Parameter
from openeo.processes import and_, arccos, array_append, array_create, cos, if_, or_, quantiles, sin

from openeo_mountains_snow.common.sun import s2_tile_sun_angles
from openeo_mountains_snow.config import SOLAR_POSITION_UDF


# openEO slope()/aspect() output unit on CDSE: radians (checked: slope max 1.19, aspect max 6.28).
SLOPE_ASPECT_IN_RADIANS = True


def shadow_mask(s2_cube, region, nir_band="B8A", cloud_shadow=None):
    """Add the scene-wide composite shadow mask (self-shadow | spectral shadow | cloud shadow) as a new band.

    `cloud_shadow`: optional boolean cube (t, y, x), e.g. OmniCloudMask class 3, as in SnowFLAKES.
    """
    # Band math runs in band callbacks, and the input cube is consumed by one branch only:
    # every extra consumer of the (expensive) input re-runs its whole upstream chain on the backend.
    sia_name = "local_solar_incidence_angle"
    names = s2_cube.metadata.band_names
    if cloud_shadow is not None:
        s2_cube = s2_cube.merge_cubes(cloud_shadow.add_dimension(name="bands", label="cloud_shadow", type="bands"))

    def closdi_of(d):
        nir, red = d[nir_band], d["B04"]
        return (1 - 1.5 * nir - 0.1 * red) * 100 / (1 + 3.5 * nir + 4.9 * red)

    # CLOSDI on self-shadow pixels (nodata elsewhere), appended as a band in a single pass.
    cube = s2_cube.apply_dimension(
        dimension="bands", process=lambda d: array_append(d, if_(d[sia_name] > 90, closdi_of(d)), "closdi_self")
    ).rename_labels(dimension="bands", target=s2_cube.metadata.band_names + ["closdi_self"])

    # threshold = 10th percentile of CLOSDI over self-shadow pixels. vector_to_raster already returns
    # a single-band cube (label "0" on CDSE), so rename that band instead of adding a dimension.
    closdi_self = cube.filter_bands(["closdi_self"])
    threshold = closdi_self.aggregate_spatial(
        geometries=region,
        reducer=lambda data: quantiles(data, probabilities=[0.1], ignore_nodata=True)
    ).vector_to_raster(target=closdi_self)
    threshold = threshold.process_with_node(threshold.result_node(), metadata=closdi_self.metadata)
    threshold = threshold.rename_labels(dimension="bands", target=["closdi_threshold"])

    def with_shadow(d):
        sia = d[sia_name]
        spectral_shadow = (closdi_of(d) - d["closdi_threshold"]) > 0
        shadow = or_(and_(spectral_shadow, and_(sia >= 70, sia <= 90)), sia > 90)
        if cloud_shadow is not None:
            shadow = or_(shadow, d["cloud_shadow"])
        return array_create([d[n] for n in names] + [shadow])

    return cube.merge_cubes(threshold).apply_dimension(dimension="bands", process=with_shadow).rename_labels(
        dimension="bands", target=names + ["shadow_mask"])


def slope_aspect(aoi, connection, cfg):
    dem_spacetime = connection.load_collection("COPERNICUS_30", spatial_extent=aoi)
    dem = dem_spacetime.reduce_dimension(dimension='t', reducer='mean')

    aspect = dem.aspect()
    slope = dem.slope()

    aspect_slope = aspect.merge_cubes(slope).rename_labels(
        dimension="bands", target=["aspect", "slope"]
    )
    return aspect_slope


def local_incidence_angle(s2_cube, aoi, time_period, connection, cfg, bands_to_retain = ["B02", "B03", "B04", "B08", "B11"]):
    # Per-pixel sun angles (radians) at the overpass, replacing the scene-constant S2 angles.
    # UDP builds have parameterised AOI/time: no STAC lookup, the UDF uses the S2 angle bands.
    context = {}
    if not isinstance(aoi, Parameter) and not isinstance(time_period, Parameter):
        context = {"s2_tiles": s2_tile_sun_angles(aoi, time_period)}
    s2_cube = s2_cube.apply_dimension(
        dimension="bands", process=UDF.from_file(str(SOLAR_POSITION_UDF), context=context)
    ).rename_labels(dimension="bands", target=s2_cube.metadata.band_names + ["zenith", "azimuth"])

    slope_aspect_cube = slope_aspect(aoi, connection, cfg)
    combined = s2_cube.merge_cubes(slope_aspect_cube)

    # degree - radians conversions
    deg2rad = math.pi / 180.0
    rad2deg = 180.0 / math.pi

    # define the solar incidence angle function per-pixel
    def compute_sia(data):
        zenith_rad = data["zenith"]
        azimuth_rad = data["azimuth"]
        slope_rad = data["slope"] if SLOPE_ASPECT_IN_RADIANS else data["slope"] * deg2rad
        aspect_rad = data["aspect"] if SLOPE_ASPECT_IN_RADIANS else data["aspect"] * deg2rad

        cos_theta = (
            cos(zenith_rad) * cos(slope_rad) +
                sin(zenith_rad) * sin(slope_rad) *
                cos(aspect_rad - azimuth_rad)
        )

        cos_theta_clipped = cos_theta.max(-1).min(1)
        local_angle = arccos(cos_theta_clipped) * rad2deg

        bands = [data[b] for b in bands_to_retain]
        bands.append(local_angle)

        return array_create( bands )

    # apply the function
    extended_cube = combined.apply_dimension(
        dimension="bands",
        process=lambda data: compute_sia(data)
    )
    extended_cube = extended_cube.rename_labels(dimension="bands", target=bands_to_retain + ["local_solar_incidence_angle"])

    return extended_cube
