# /// script
# dependencies = [
#   "pvlib"
# ]
# ///
"""Downscale AGERA5 meteo to the DEM in one pass (same math as temperature_downscaling_udf + incidence_angle_udf).

Input bands: temperature-mean (K), precipitation (mm/day), solar-radiation-flux (W/m²), zenith, azimuth (rad),
geopotential (reference height, m), DEM (m), aspect, slope (degrees).
Output bands, in this order: temperature (°C, monthly lapse rate, MicroMet), precipitation (passed through),
shortwave (W/m², corrected for the local solar incidence angle).
Context: ``hemisphere`` ("north" or "south", default "north") selects the lapse-rate table.
"""
import numpy as np
import pandas as pd
import pvlib
import xarray as xr

# K/m, January..December
LAPSE_RATE_NORTH = np.array([4.4, 5.9, 7.1, 7.8, 8.1, 8.2, 8.1, 8.1, 7.7, 6.8, 5.5, 4.7]) / 1000.0
LAPSE_RATE_SOUTH = np.array([8.1, 8.1, 7.7, 6.8, 5.5, 4.7, 4.4, 5.9, 7.1, 7.8, 8.1, 8.2]) / 1000.0


def apply_datacube(cube: xr.DataArray, context: dict) -> xr.DataArray:
    band = lambda name: cube.sel(bands=name, drop=True)
    table = LAPSE_RATE_SOUTH if (context or {}).get("hemisphere") == "south" else LAPSE_RATE_NORTH
    if "t" in cube.dims:
        lapse_rate = xr.DataArray(table[cube.t.dt.month.values - 1], dims="t", coords={"t": cube.t})
    else:  # apply_dimension over bands: one date per call, in attrs
        lapse_rate = table[pd.Timestamp(cube.attrs["t"]).month - 1]
    temperature = band("temperature-mean") - 273.15 + lapse_rate * (band("geopotential") - band("DEM"))

    zenith = band("zenith")
    incidence = pvlib.irradiance.aoi(surface_tilt=band("slope").values, surface_azimuth=band("aspect").values,
                                     solar_zenith=np.degrees(zenith.values),
                                     solar_azimuth=np.degrees(band("azimuth").values))
    cos_i = np.clip(np.cos(np.radians(incidence)), 0, 1)
    shortwave = band("solar-radiation-flux") * (cos_i / (np.cos(zenith) + 1e-6))

    out = xr.concat([temperature, band("precipitation"), shortwave], dim="bands")
    return out.assign_coords(bands=["temperature", "precipitation", "shortwave"]).transpose(*cube.dims)
