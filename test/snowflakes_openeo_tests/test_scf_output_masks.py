"""Check final mask values through the actual serialized openEO process graph."""

import numpy as np
import pytest
import xarray as xr
from openeo.internal.graph_building import PGNode
from openeo.metadata import Band, BandDimension, CubeMetadata
from openeo.rest.datacube import DataCube

from openeo_mountains_snow.config import build_scf_config
from openeo_mountains_snow.snow_cover_fraction import snow_cover_fraction as scf


def input_cube(names, collection="inputs"):
    metadata = CubeMetadata(dimensions=[BandDimension("bands", [Band(name) for name in names])])
    return DataCube(PGNode("load_collection", id=collection), metadata=metadata)


def evaluate(graph, collections, parameters=None):
    """Evaluate the small standard-process subset used by final output masking."""
    cache = {}

    def resolve(value):
        if isinstance(value, dict) and "from_node" in value:
            return node(value["from_node"])
        if isinstance(value, dict) and "from_parameter" in value:
            return parameters[value["from_parameter"]]
        return value

    def node(name):
        if name in cache:
            return cache[name]
        process = graph[name]
        args = {k: resolve(v) for k, v in process["arguments"].items()}
        pid = process["process_id"]
        if pid == "load_collection":
            result = collections[args["id"]]
        elif pid == "filter_bands":
            result = args["data"].sel(bands=args["bands"])
        elif pid == "reduce_dimension":
            result = evaluate(args["reducer"]["process_graph"], collections,
                              {"data": args["data"], "context": None})
        elif pid == "first":
            result = args["data"].isel(bands=0, drop=True)
        elif pid == "apply":
            result = evaluate(args["process"]["process_graph"], collections,
                              {"x": args["data"], "context": None})
        elif pid == "is_valid":
            result = np.isfinite(args["x"])
        elif pid == "eq":
            result = args["x"] == args["y"]
        elif pid == "neq":
            result = args["x"] != args["y"]
        elif pid == "if":
            result = xr.where(args["value"], args["accept"], args["reject"])
        elif pid == "mask":
            result = xr.where(args["mask"], args["replacement"], args["data"])
        else:
            raise AssertionError(f"Unsupported test process: {pid}")
        cache[name] = result
        return result

    return node(next(name for name, process in graph.items() if process.get("result")))


def test_final_masks_restore_codes_after_masked_classification():
    # Cloud/water spectra were excluded from prediction, leaving classifier 255.
    names = ["glacier", "water_mask", "cloud_mask", "source_valid"]
    inputs = xr.DataArray(
        [[0, 0, 1, 1, 1, 1, 0, 0],
         [0, 0, 0, 1, 1, 1, 0, 0],
         [0, 1, 0, 0, 1, 1, 0, 0],
         [1, 1, 1, 1, 1, 0, 1, np.nan]],
        dims=("bands", "x"), coords={"bands": names},
    )
    predictions = xr.DataArray([[42, 255, 255, 255, 255, 255, np.nan, 42]],
                               dims=("bands", "x"), coords={"bands": ["representative"]})
    graph = scf.finalize_scf_cube(input_cube(["representative"], "scf"), input_cube(names)).flat_graph()
    result = evaluate(graph, {"inputs": inputs, "scf": predictions}).transpose("bands", "x")
    np.testing.assert_array_equal(result.values, [[42, 205, 215, 210, 205, 255, 255, 255]])


def test_final_masks_are_downstream_of_classifier():
    names = ["B03", "glacier", "water_mask", "cloud_mask", "source_valid"]
    graph = scf.apply_representative_pixels(input_cube(names), neighborhood_size=32).flat_graph()
    result = next(process for process in graph.values() if process.get("result"))
    codes = []
    while result["process_id"] == "mask":
        codes.append(result["arguments"]["replacement"])
        result = graph[result["arguments"]["data"]["from_node"]]
    assert codes == [255, 205, 210, 215]
    neighborhood = next(n for n in graph.values() if n["process_id"] == "apply_neighborhood")
    udf = next(n for n in neighborhood["arguments"]["process"]["process_graph"].values()
               if n["process_id"] == "run_udf")
    assert udf["arguments"]["context"]["apply_output_masks"] is False


def test_sentinel2_builder_rejects_missing_masks(monkeypatch):
    monkeypatch.setattr(scf, "snowflake_inputs_cube", lambda *args: input_cube(["B03", "glacier"]))
    with pytest.raises(ValueError, match="missing mask bands.*cloud_mask.*source_valid.*water_mask"):
        scf.snow_cover_fraction_cube(None, None, None, build_scf_config(), neighborhood_size=32)
