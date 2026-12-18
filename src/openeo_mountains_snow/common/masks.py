"""Cloud, water and glacier masks (openEO process graphs)."""

import openeo
from omegaconf import DictConfig
from openeo.processes import any, array_create, if_


def omnicloudmask_classes(s2_dn, cfg: DictConfig, dilation_iterations: int = 3):
    """OmniCloudMask on L1C via predict_onnx: 0 clear, 1 thick cloud, 2 thin cloud, 3 shadow, 255 nodata.

    `s2_dn`: L1C cube in raw DN (not yet scaled to reflectance) containing B04, B03 and B8A.
    Thick cloud is dilated like SnowFLAKES `create_omnicloudmask` (scipy binary_dilation, cross
    structure, `dilation_iterations` times == diamond of that radius).
    """
    names = ["B04", "B03", "B8A"]  # band order required by the model
    rgn = s2_dn.apply_dimension(
        dimension="bands", process=lambda d: array_create([d[n] for n in names])
    ).rename_labels(dimension="bands", target=names)
    rgn = rgn.process("convert_data_type", data=rgn, data_type="float32")
    predicted = rgn.process("predict_onnx", data=rgn, model=cfg.omnicloudmask.model_url)
    classes = predicted.reduce_dimension(dimension="bands", reducer=lambda x: x.array_element(0))

    r = dilation_iterations
    kernel = [[1 if abs(i) + abs(j) <= r else 0 for j in range(-r, r + 1)] for i in range(-r, r + 1)]
    thick_dilated = (classes.apply(lambda x: if_(x == 1, 1, 0))
                     .apply_kernel(kernel)
                     .apply(lambda x: x > 0))
    return classes.mask(thick_dilated, replacement=1)


def glacier_mask(region, conn: openeo.Connection, cfg: DictConfig):
    """True on glacier pixels from the hosted glacier STAC collection, None if not configured."""
    if cfg.glacier_mask.stac_url is None:
        return None
    glacier = conn.load_stac(cfg.glacier_mask.stac_url, spatial_extent=region, bands=[cfg.glacier_mask.band])
    return glacier.max_time().reduce_dimension(dimension="bands", reducer=lambda x: x[0] == 1)


def cloud_water_mask(region, time_period, conn: openeo.Connection, cfg:DictConfig, classes=None):
    """`classes`: `omnicloudmask_classes` output; required when `cfg.omnicloudmask.model_url` is set."""
    cloud, water = cloud_water_masks(region, time_period, conn, cfg, classes=classes)
    return cloud | water


def cloud_water_masks(region, time_period, conn: openeo.Connection, cfg: DictConfig, classes=None):
    """Return separate cloud and water masks for training exclusion and output codes.

    `classes`: `omnicloudmask_classes` output; required when `cfg.omnicloudmask.model_url` is set.
    """
    if cfg.omnicloudmask.model_url is not None:
        cloud_mask = classes.apply(lambda x: (x == 1).or_(x == 2))
    else:
        scl = conn.load_collection(
            cfg.sentinel2_l2a.collection,
            spatial_extent=region,
            temporal_extent=time_period,

            bands=[cfg.sentinel2_l2a.scl_band])

        cloud_mask = scl.reduce_dimension(dimension="bands", reducer=lambda x: any([ x[0] == cloud_value for cloud_value in cfg.sentinel2_l2a.cloud_values]))

    water = conn.load_collection(
        cfg.water_mask.collection,
        spatial_extent=region,
        bands=[cfg.water_mask.band]).max_time()

    water_mask = water.reduce_dimension(dimension="bands", reducer=lambda x: any(
        [x[0] == water_value for water_value in cfg.water_mask.water_values]))

    return cloud_mask, water_mask
