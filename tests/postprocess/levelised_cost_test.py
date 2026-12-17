import numpy as np
import xarray as xr


def test_total_generation_weights_output_without_double_counting_exports(
    simple_supply_build_func,
):
    techs = ["supply", "conversion", "storage", "transmission", "demand"]
    coords = {
        "nodes": ["a"],
        "techs": techs,
        "carriers": ["power"],
        "timesteps": [0, 1],
    }
    flow = np.array([[[[10, 20]], [[3, 4]], [[5, 6]], [[7, 8]], [[9, 10]]]])
    ds = xr.Dataset(
        {
            "flow_out": (("nodes", "techs", "carriers", "timesteps"), flow),
            "flow_export": (
                ("nodes", "techs", "carriers", "timesteps"),
                np.array([[[[2, 5]], [[1, 2]], [[0, 0]], [[0, 0]], [[0, 0]]]]),
            ),
            "timestep_weights": ("timesteps", [2, 3]),
            "base_tech": ("techs", techs),
            "active": True,
        },
        coords=coords,
    )
    backend = simple_supply_build_func.backend
    backend.inputs = ds
    result = backend._add_postprocessed(
        "generated_energy", backend.math.postprocessed.root["generated_energy"], ds
    )
    assert result.sel(techs="supply", carriers="power").item() == 80
    assert result.sel(techs="conversion", carriers="power").item() == 18
    assert set(result.dropna("techs", how="all").techs.values) == {
        "supply",
        "conversion",
    }

    output = backend._add_postprocessed(
        "total_generation", backend.math.postprocessed.root["total_generation"], ds
    )
    assert output.sel(techs="storage", carriers="power").item() == 28
    assert output.sel(techs="transmission", carriers="power").item() == 38
    ds["generated_energy"] = result
    ds["cost"] = (("nodes", "techs", "costs"), np.array([[[8], [10], [2], [1], [0]]]))
    ds = ds.assign_coords(costs=["money"])
    backend.inputs = ds
    total = backend._add_postprocessed(
        "total_levelised_cost",
        backend.math.postprocessed.root["total_levelised_cost"],
        ds,
    )
    assert total.sel(carriers="power", costs="money").item() == 21 / 98
