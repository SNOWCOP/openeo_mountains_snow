"""
Temperature and shortwave radiation downscaling module.

Downscales AGERA5 temperature and shortwave radiation from coarse resolution to the
high-resolution DEM using monthly lapse rates and topographic corrections.
"""

from openeo import DataCube, UDF
from openeo.processes import array_create

from openeo_mountains_snow.config import METEO_DOWNSCALING_UDF, SOLAR_POSITION_UDF


def downscale_meteo(agera: DataCube, static: DataCube, hemisphere: str) -> DataCube:
    """
    Downscale AGERA5 temperature and shortwave radiation to the DEM in one chain, so AGERA5 is loaded once.

    Temperature uses the monthly lapse rate of the hemisphere; shortwave is corrected for the local
    solar incidence angle (slope/aspect in degrees, aspect clockwise from north).

    Args:
        agera: AGERA5 cube on the DEM grid, bands `2m_temperature_mean`, `total_precipitation`,
            `solar_radiation_flux` (raw, scale 0.01 / J/m²/day)
        static: no-time cube on the DEM grid with bands `geopotential` (reference height, m), `DEM` (m),
            `aspect`, `slope` (degrees)
        hemisphere: "north" or "south", selects the lapse-rate table

    Returns:
        DataCube with bands `temperature_downscaled` (°C), `precipitation` (mm/day),
        `shortwave-radiation-flux-downscaled` (W/m²)
    """
    labels = ["temperature-mean", "precipitation", "solar-radiation-flux"]
    scaled = agera.apply_dimension(dimension="bands", process=lambda d: array_create([
        d["2m_temperature_mean"] * 0.01,  # K
        d["total_precipitation"] * 0.01,  # mm/day
        d["solar_radiation_flux"] / 86400,  # J/m²/day -> W/m² (daily mean)
    ])).rename_labels(dimension="bands", target=labels)
    with_sunpos = scaled.apply_dimension(dimension="bands", process=UDF.from_file(str(SOLAR_POSITION_UDF)))
    with_sunpos = with_sunpos.rename_labels(dimension="bands", target=labels + ["zenith", "azimuth"])
    return (with_sunpos.merge_cubes(static)
            .apply_dimension(dimension="bands",
                             process=UDF.from_file(str(METEO_DOWNSCALING_UDF), context={"hemisphere": hemisphere}))
            # backend keeps the 9 input labels for the 3-band UDF output; keep only the first 3
            .filter_bands(labels)
            .rename_labels(dimension="bands",
                           target=["temperature_downscaled", "precipitation", "shortwave-radiation-flux-downscaled"]))