"""AOI helpers."""

import shapely


def aoi_shape(aoi):
    """Shapely geometry (EPSG:4326) from a shapely geometry or GeoJSON (Feature)Collection."""
    if isinstance(aoi, dict):
        features = aoi.get("features", [aoi])
        return shapely.unary_union([shapely.geometry.shape(f.get("geometry", f)) for f in features])
    return aoi
