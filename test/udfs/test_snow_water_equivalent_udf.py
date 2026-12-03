import numpy as np

from openeo_mountains_snow.config import SWE_RECONSTRUCTION_UDF


def swe_cube(make_cube, sca, ta=10.0, precip=0.0, sw=200.0):
    """Bands as merged by snow_water_equivalent_cube: SCA, temperature, precipitation, shortwave."""
    return make_cube({"sca": sca, "ta": np.full_like(sca, ta), "precip": np.full_like(sca, precip),
                      "sw": np.full_like(sca, sw)})


def test_snow_free_gives_zero_swe(make_cube, run_udf):
    cube = swe_cube(make_cube, np.zeros((6, 3, 4)))
    result = run_udf(SWE_RECONSTRUCTION_UDF, cube)
    assert result.dims == ("t", "bands", "y", "x")
    assert list(result.bands.values) == ["swe", "days_since_obs"]
    np.testing.assert_array_equal(result.t.values, cube.t.values)
    np.testing.assert_array_equal(result.sel(bands="swe").values, 0)
    np.testing.assert_array_equal(result.sel(bands="days_since_obs").values, 0)


def test_cloud_is_carried_and_marked_with_its_age(make_cube, run_udf):
    sca = np.zeros((6, 3, 4))
    sca[3:5] = 205
    result = run_udf(SWE_RECONSTRUCTION_UDF, swe_cube(make_cube, sca))
    assert (result.sel(bands="swe").values == 0).all()
    assert (result.sel(bands="days_since_obs").values[:, 0, 0] == [0, 0, 0, 1, 2, 0]).all()


def test_days_before_first_observation_count_down_and_never_observed_is_nan(make_cube, run_udf):
    sca = np.zeros((4, 3, 4))
    sca[:2] = 205
    sca[:, 0, 0] = 205  # never observed
    result = run_udf(SWE_RECONSTRUCTION_UDF, swe_cube(make_cube, sca))
    age = result.sel(bands="days_since_obs").values
    assert (age[:, 1, 1] == [-2, -1, 0, 0]).all()
    assert np.isnan(age[:, 0, 0]).all()
    assert np.isnan(result.sel(bands="swe").values[:, 0, 0]).all()


def test_daily_meteo_is_used(make_cube, run_udf):
    # snow onset, two cold snowy days, three melt days, melt-out
    sca = np.repeat(np.array([0, 100, 100, 100, 100, 100, 0, 0], float)[:, None, None], 3, axis=1).repeat(4, axis=2)
    ta = np.repeat(np.array([5, -5, -5, 5, 5, 5, 5, 5], float)[:, None, None], 3, axis=1).repeat(4, axis=2)
    precip = np.where(ta < 0, 10.0, 0.0)  # above the 5 mm/day accumulation threshold
    hotter = ta.copy()
    hotter[4] = 15.0  # differs only after day 0
    mild = run_udf(SWE_RECONSTRUCTION_UDF, swe_cube(make_cube, sca, ta=ta, precip=precip))
    hot = run_udf(SWE_RECONSTRUCTION_UDF, swe_cube(make_cube, sca, ta=hotter, precip=precip))
    assert np.nanmax(mild.sel(bands="swe").values) > 0
    assert not np.array_equal(mild.values, hot.values, equal_nan=True)


def test_unknown_days_do_not_erase_the_snowpack(make_cube, run_udf):
    # missing first date (NaN) and a cloudy day (205) inside the snow period
    sca = np.repeat(np.array([np.nan, 100, 100, 205, 100, 100, 0, 0])[:, None, None], 3, axis=1).repeat(4, axis=2)
    ta = np.repeat(np.array([5, -5, -5, 5, 5, 5, 5, 5], float)[:, None, None], 3, axis=1).repeat(4, axis=2)
    precip = np.where(ta < 0, 10.0, 0.0)
    swe = run_udf(SWE_RECONSTRUCTION_UDF, swe_cube(make_cube, sca, ta=ta, precip=precip)).sel(bands="swe").values
    assert np.isfinite(swe).all()  # unknown days are carried, not masked
    assert (swe[4] > 0).all()


def test_no_melt_in_first_122_days_of_hydrological_year():
    from openeo_mountains_snow.snow_water_equivalent.udfs.snow_water_equivalent_udf import no_melt_dates
    t = np.array(["2023-09-30", "2023-10-01", "2024-01-31", "2024-02-01"], dtype="datetime64[D]")
    np.testing.assert_array_equal(no_melt_dates(t, "10-01", 122), [False, True, True, False])
    south = np.array(["2023-03-31", "2023-04-01", "2023-08-01", "2023-08-02"], dtype="datetime64[D]")
    np.testing.assert_array_equal(no_melt_dates(south, "04-01", 122), [False, True, True, False])


def test_hydrological_year_start_blocks_early_melt(make_cube, run_udf):
    sca = np.repeat(np.array([0, 100, 100, 100, 100, 100, 0, 0], float)[:, None, None], 3, axis=1).repeat(4, axis=2)
    ta = np.repeat(np.array([5, -5, -5, 5, 5, 5, 5, 5], float)[:, None, None], 3, axis=1).repeat(4, axis=2)
    cube = swe_cube(make_cube, sca, ta=ta, precip=np.where(ta < 0, 10.0, 0.0))  # starts 2023-01-01
    melting = run_udf(SWE_RECONSTRUCTION_UDF, cube, context={"hydrological_year_start": "04-01"})
    frozen = run_udf(SWE_RECONSTRUCTION_UDF, cube, context={"hydrological_year_start": "10-01"})
    assert np.nanmax(melting.sel(bands="swe").values) > 0
    np.testing.assert_array_equal(np.nan_to_num(frozen.sel(bands="swe").values), 0)  # no melt -> nothing to reconstruct


def test_basin_sca_gaps_are_interpolated(make_cube, run_udf):
    # basin SCA 0 -> (missing) -> 40: the interpolated +20 step on the warm wet day triggers accumulation
    sca = np.repeat(np.array([0, 100, 100, 100, 0, 0], float)[:, None, None], 3, axis=1).repeat(4, axis=2)
    precip = np.zeros_like(sca)
    precip[1] = 10.0
    cube = swe_cube(make_cube, sca, ta=5.0, precip=precip)
    dates = [str(t)[:10] for t in cube.t.values]
    basin = {dates[0]: 0.0, dates[2]: 40.0, dates[3]: 40.0, dates[4]: 40.0, dates[5]: 40.0}
    result = run_udf(SWE_RECONSTRUCTION_UDF, cube, context={"basin_sca": basin})
    assert np.nanmax(result.sel(bands="swe").values) > 0


def test_basin_sca_context_replaces_neighborhood_sca(make_cube, run_udf):
    # warm, wet snowfall day: only accumulation if the SCA increases by more than 10 points
    sca = np.repeat(np.array([0, 100, 100, 100, 0, 0], float)[:, None, None], 3, axis=1).repeat(4, axis=2)
    precip = np.zeros_like(sca)
    precip[1] = 10.0
    cube = swe_cube(make_cube, sca, ta=5.0, precip=precip)
    local = run_udf(SWE_RECONSTRUCTION_UDF, cube)
    flat_basin = {str(t)[:10]: 20.0 for t in cube.t.values}
    basin = run_udf(SWE_RECONSTRUCTION_UDF, cube, context={"basin_sca": flat_basin})
    assert np.nanmax(local.sel(bands="swe").values) > 0
    np.testing.assert_array_equal(basin.sel(bands="swe").values, 0)
