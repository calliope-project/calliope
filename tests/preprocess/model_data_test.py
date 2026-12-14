import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import calliope
from calliope import exceptions, io
from calliope.preprocess import (
    ModelDataBuilder,
    ModelDataCleaner,
    data_tables,
    model_math,
    prepare_model_definition,
)
from calliope.schemas.data_table_schema import CalliopeDataTables
from calliope.schemas.dimension_data_schema import (
    CalliopeNodes,
    CalliopeTechs,
    IndexedData,
)
from calliope.util import DATETIME_DTYPE

from ..common.util import build_test_model as build_model
from ..common.util import check_error_or_warning


@pytest.fixture(
    scope="class",
    params=[
        "",
        ",link_data_table_base_tech",
        ",link_data_table_from_to",
        ",link_data_table_from_only",
    ],
)
def model_def(request, minimal_test_model_path):
    model_def_override = prepare_model_definition(
        io.read_rich_yaml(minimal_test_model_path),
        scenario=f"simple_supply,empty_tech_node{request.param}",
        definition_path=minimal_test_model_path,
    )
    return model_def_override


@pytest.fixture(scope="class")
def tables(model_def, minimal_test_model_path):
    return [
        data_tables.DataTable(table, table_dict, None, minimal_test_model_path)
        for table, table_dict in model_def.definition.data_tables.root.items()
    ]


@pytest.fixture(scope="class")
def math_priority(model_def):
    return model_math.get_math_priority(model_def.config.init)


@pytest.fixture(scope="class")
def math(model_def, math_priority):
    math = model_math.build_math(
        math_priority,
        model_def.math.init.model_dump(),
        validate=model_def.config.init.pre_validate_math_strings,
    )
    return math


@pytest.fixture(scope="class")
def config(default_config, model_def):
    updated_config = default_config.update(model_def.config.model_dump())
    return updated_config


@pytest.fixture(scope="class")
def simple_da():
    data = {("foo", 1): [True, 10], ("foo", 2): [False, 20], ("bar", 1): [True, 30]}
    da = pd.Series(data).rename_axis(index=["foobar", "foobaz"]).to_xarray()
    return da


@pytest.fixture(scope="class")
def timeseries_da():
    data = {
        ("2005-01-01 00:00", "bar"): [True, 10],
        ("2005-01-01 01:00", "bar"): [False, 20],
    }
    da = pd.Series(data).rename_axis(index=["timesteps", "foobaz"]).to_xarray()
    da.coords["timesteps"] = da.coords["timesteps"].astype("datetime64[ns]")
    return da


@pytest.fixture
def model_data_builder(model_def, config, math, tables):
    return ModelDataBuilder(config.init, model_def.definition, math, tables)


@pytest.fixture
def model_data_builder_w_params(model_data_builder: ModelDataBuilder):
    model_data_builder.add_node_tech_data()
    return model_data_builder


@pytest.fixture(scope="class")
def model_data_builder_built_data(config, model_def, math, tables):
    builder = ModelDataBuilder(config.init, model_def.definition, math, tables)
    builder.build()
    return builder.dataset


@pytest.fixture
def model_data_cleaner(
    model_data_builder_built_data, config, model_def, math, math_priority
):
    return ModelDataCleaner(
        config.init,
        model_data_builder_built_data,
        math,
        model_def.runtime.update({"math_priority": math_priority}),
    )


@pytest.fixture
def model_data_cleaner_with_def_matrix(model_data_cleaner):
    model_data_cleaner.clean_data_from_undefined_members()
    return model_data_cleaner


@pytest.fixture
def debug_caplog(caplog):
    caplog.set_level(logging.DEBUG, logger="calliope.preprocess")
    return caplog


@pytest.mark.filterwarnings("ignore:(?s).*Converting non-nanosecond precision datetime")
class TestModelDataBuilder:
    def test_add_node_tech_data(self, model_data_builder_w_params: ModelDataBuilder):
        assert set(model_data_builder_w_params.dataset.nodes.values) == {"a", "b", "c"}
        assert set(model_data_builder_w_params.dataset.techs.values) == {
            "test_supply_elec",
            "test_demand_elec",
            "test_link_a_b_elec",
            "test_link_a_b_heat",
        }
        assert set(model_data_builder_w_params.dataset.carriers.values) == {
            "electricity",
            "heat",
        }
        assert set(model_data_builder_w_params.dataset.data_vars.keys()) == {
            "active",
            "distance",
            "name",
            "carrier_out",
            "carrier_in",
            "base_tech",
            "flow_cap_max",
            "source_use_max",
            "flow_out_eff",
            "sink_use_equals",
            "link_from",
            "link_to",
            "one_way",
            "latitude",
            "longitude",
        }

    def test_get_relevant_node_refs_ts_data(self, model_data_builder: ModelDataBuilder):
        techs_def = CalliopeTechs.model_validate(
            {
                "foo": {
                    "key3": {"data": None, "index": [["foo"]], "dims": ["foobar"]},
                    "key4": 1,
                    "key5": "foobar",
                },
                "bar": None,
            }
        )
        expected_tech_def = CalliopeTechs.model_validate(
            {
                "foo": {
                    "key3": {"data": None, "index": [["foo"]], "dims": ["foobar"]},
                    "key4": 1,
                    "key5": "foobar",
                },
                "bar": None,
            }
        )
        model_data_builder._get_relevant_node_refs(techs_def, "A")
        assert techs_def == expected_tech_def

    def test_get_relevant_node_refs_no_ts_data(
        self, model_data_builder: ModelDataBuilder
    ):
        techs_def = CalliopeTechs.model_validate(
            {
                "foo": {
                    "key1": 1,
                    "key2": {"data": 1},
                    "key3": {"data": 1, "index": [["foo"]], "dims": ["foobar"]},
                },
                "bar": None,
            }
        )
        refs = model_data_builder._get_relevant_node_refs(techs_def, "A")
        assert set(refs) == set(["key1", "key2", "key3"])

    def test_get_relevant_node_refs_parent_at_node_not_supported(
        self, model_data_builder: ModelDataBuilder
    ):
        techs_def = CalliopeTechs.model_validate(
            {"bar": {"key1": 1}, "foo": {"base_tech": "supply"}, "baz": None}
        )
        with pytest.raises(exceptions.ModelError) as excinfo:
            model_data_builder._get_relevant_node_refs(techs_def, "A")

        assert check_error_or_warning(
            excinfo,
            "(nodes, A), (techs, foo) | Defining a technology `base_tech` at a node is not supported",
        )

    @pytest.mark.parametrize(
        ("param_data", "expected_da"),
        [
            ({"data": 1, "index": [[]], "dims": []}, xr.DataArray(1)),
            (
                {"data": 1, "index": [["foobar"]], "dims": ["foo"]},
                pd.Series({"foobar": 1}).rename_axis(index="foo").to_xarray(),
            ),
        ],
    )
    def test_param_dict_to_array(
        self, model_data_builder: ModelDataBuilder, param_data, expected_da
    ):
        da = model_data_builder._input_data_to_array(
            "foo", IndexedData.model_validate(param_data)
        )
        assert da.equals(expected_da)

    def test_definition_dict_to_ds(self, model_data_builder: ModelDataBuilder):
        definition = CalliopeTechs.model_validate(
            {
                "test_idx": {
                    "foo": 1,
                    "bar": {"data": True, "index": "foobaz", "dims": "foobar"},
                }
            }
        )
        dim_name = "techs"
        param_ds = model_data_builder._definition_to_ds(definition, dim_name)
        expected_ds = xr.Dataset(
            {
                "foo": pd.Series({"test_idx": 1}).rename_axis(index=dim_name),
                "bar": pd.Series({("test_idx", "foobaz"): True})
                .rename_axis(index=[dim_name, "foobar"])
                .to_xarray(),
                "active": pd.Series({"test_idx": True}).rename_axis(index=dim_name),
                "base_tech": pd.Series({"test_idx": float("nan")}).rename_axis(
                    index=dim_name
                ),
            }
        )
        assert param_ds.broadcast_equals(expected_ds)

    @pytest.mark.parametrize(
        ("input_idx", "expected_idx"),
        [
            ("foo", [["foo"]]),
            (["foo"], [["foo"]]),
            ([["foo"]], [["foo"]]),
            (["foo", "bar"], [["foo"], ["bar"]]),
            ([["foo", "bar"], ["foo", "baz"]], [["foo", "bar"], ["foo", "baz"]]),
        ],
    )
    def test_prepare_param_dict_indexed_idx(
        self, model_data_builder: ModelDataBuilder, input_idx, expected_idx
    ):
        dict_skeleton = {"data": 1, "dims": ["foo"]}
        output = model_data_builder._prepare_input_data(
            "foo", {"index": input_idx, **dict_skeleton}
        )
        assert output == IndexedData(data=1, dims=["foo"], index=expected_idx)

    @pytest.mark.parametrize(
        ("input_dim", "expected_dim"),
        [("foo", ["foo"]), (["foo"], ["foo"]), (["foo", "bar"], ["foo", "bar"])],
    )
    def test_prepare_param_dict_indexed_dim(
        self, model_data_builder: ModelDataBuilder, input_dim, expected_dim
    ):
        dict_skeleton = {"data": 1, "index": [["foo"]]}
        output = model_data_builder._prepare_input_data(
            "foo", {"dims": input_dim, **dict_skeleton}
        )
        assert output == IndexedData(data=1, dims=expected_dim, index=[["foo"]])

    def test_prepare_param_dict_unindexed(self, model_data_builder: ModelDataBuilder):
        output = model_data_builder._prepare_input_data("foo", 1)
        assert output == IndexedData(data=1, index=[[]], dims=[])

    def test_prepare_param_dict_lookup(
        self, model_data_builder: ModelDataBuilder, simple_da: xr.DataArray
    ):
        model_data_builder.math = model_data_builder.math.update(
            {
                "lookups": {
                    "lookup_arr": {"pivot_values_to_dim": "foobar", "dtype": "bool"}
                }
            }
        )
        model_data_builder.dataset["orig"] = simple_da
        output = model_data_builder._prepare_input_data("lookup_arr", ["foo", "bar"])
        assert output == IndexedData(
            data=True, index=[["foo"], ["bar"]], dims=["foobar"]
        )

    def test_prepare_param_dict_not_lookup(self, model_data_builder: ModelDataBuilder):
        with pytest.raises(ValueError) as excinfo:  # noqa: PT011, false positive
            model_data_builder._prepare_input_data("foo", ["foo", "bar"])
        assert check_error_or_warning(
            excinfo, "foo | Cannot pass un-indexed list input data"
        )

    @pytest.mark.parametrize("param_data", [1, [1], [1, 2, 3]])
    def test_prepare_param_dict_no_broadcast_allowed(
        self, model_data_builder, param_data
    ):
        new_config = model_data_builder.config.update({"broadcast_input_data": False})
        model_data_builder.config = new_config
        param_dict = {"data": param_data, "index": [["foo"], ["bar"]], "dims": "foobar"}
        with pytest.raises(exceptions.ModelError) as excinfo:  # noqa: PT011, false positive
            model_data_builder._prepare_input_data("foo", param_dict)
        assert check_error_or_warning(
            excinfo,
            f"foo | Length mismatch between data ({param_data}) and index ([['foo'], ['bar']]) in input definition",
        )

    def test_inherit_techs_from_full_model(self, model_data_builder: ModelDataBuilder):
        """Without a `base_def` to start off inheritance chaining, the full model tech definition will be used to find keys."""
        new_def_dict = model_data_builder._inherit_techs()
        assert new_def_dict.root.keys() == {
            "test_supply_gas",
            "test_supply_elec",
            "test_supply_coal",
            "test_supply_plus",
            "test_storage",
            "test_conversion",
            "test_conversion_plus",
            "test_chp",
            "test_demand_elec",
            "test_demand_heat",
            "test_demand_coal",
            "test_link_a_b_elec",
            "test_link_a_b_heat",
        }

    def test_inherit_techs(self, model_data_builder: ModelDataBuilder, dummy_int):
        """`dim_def` overrides content of base model definition."""
        model_data_builder.model_definition = (
            model_data_builder.model_definition.update(
                {"techs.foo.base_tech": "supply", "techs.foo.param1": 2}
            )
        )

        def_dict = {"foo": {"param1": dummy_int}}
        new_def_dict = model_data_builder._inherit_techs(
            base_def=CalliopeTechs.model_validate(def_dict)
        )
        assert new_def_dict == CalliopeTechs.model_validate(
            {"foo": {"param1": dummy_int, "base_tech": "supply"}}
        )

    def test_inherit_techs_empty_def(self, model_data_builder: ModelDataBuilder):
        """An empty `base_def` entry can be handled, by returning the model definition for that entry."""
        model_data_builder.model_definition = (
            model_data_builder.model_definition.update(
                {"techs.foo.base_tech": "supply", "techs.foo.my_param": 2}
            )
        )

        def_dict = {"foo": None}
        new_def_dict = model_data_builder._inherit_techs(
            base_def=CalliopeTechs.model_validate(def_dict)
        )
        assert new_def_dict == CalliopeTechs.model_validate(
            {"foo": {"my_param": 2, "base_tech": "supply"}}
        )

    def test_links_to_node_format_all_active(
        self, debug_caplog, model_data_builder: ModelDataBuilder
    ):
        node_def = CalliopeNodes.model_validate(
            {
                "a": {"techs": {"foo": {"base_tech": "supply"}}},
                "b": {"techs": {"bar": {"base_tech": "demand"}}},
            }
        )
        link_def = model_data_builder._links_to_node_format(node_def)

        assert set(link_def.root.keys()) == {"a", "b"}
        assert all(
            set(node.techs.root.keys()) == {"test_link_a_b_heat", "test_link_a_b_elec"}
            for node in link_def.root.values()
        )

    def test_links_to_node_format_skips_undefined_node(
        self, debug_caplog, model_data_builder: ModelDataBuilder
    ):
        node_def = CalliopeNodes.model_validate(
            {"a": {"techs": {"foo": {"base_tech": "supply"}}}}
        )
        link_def = model_data_builder._links_to_node_format(node_def)

        assert not link_def.root
        assert "not defined in model nodes" in debug_caplog.text

    @pytest.mark.parametrize("coord_name", ["foosteps", "barsteps"])
    def test_add_to_dataset_timeseries(
        self, debug_caplog, model_data_builder: ModelDataBuilder, coord_name
    ):
        model_data_builder.math = model_data_builder.math.update(
            {"dimensions": {coord_name: {"dtype": "datetime", "iterator": "i"}}}
        )
        new_idx = pd.Index(["2005-01-01 00:00", "2005-01-01 01:00"], name=coord_name)
        new_param = pd.DataFrame({"ts_data": [True, False]}, index=new_idx).to_xarray()
        model_data_builder._add_to_dataset(new_param, "foo")

        assert (
            f"foo | dimensions | Updating values of `{coord_name}` to datetime type"
            in debug_caplog.text
        )
        assert (
            model_data_builder.dataset.coords[coord_name].dtype.kind == DATETIME_DTYPE
        )
        assert "ts_data" in model_data_builder.dataset

    def test_add_to_dataset_no_timeseries(
        self,
        debug_caplog,
        model_data_builder: ModelDataBuilder,
        simple_da: xr.DataArray,
    ):
        new_param = simple_da.copy().to_dataset(name="non_ts_data")
        model_data_builder._add_to_dataset(new_param, "foo")

        assert "datetime type" not in debug_caplog.text
        # make sure nothing has changed in the array
        assert "non_ts_data" in model_data_builder.dataset
        assert model_data_builder.dataset["non_ts_data"].equals(simple_da)

    @pytest.mark.parametrize(
        "data", [[1.0, 2.0], ["1.0", "2.0"], [1, "2.0"], ["1", 2.0]]
    )
    def test_update_float_dims(
        self, debug_caplog, model_data_builder: ModelDataBuilder, data
    ):
        new_idx = pd.Index(data, name="bar")
        new_param = pd.DataFrame({"my_data": [True, False]}, index=new_idx).to_xarray()
        model_data_builder.math = model_data_builder.math.update(
            {"dimensions": {"bar": {"dtype": "float", "iterator": "i"}}}
        )
        updated_ds = model_data_builder._update_dtypes(new_param.coords, "foo")

        assert (
            "foo | dimensions | Updating values of `bar` to float type"
            in debug_caplog.text
        )
        assert updated_ds["bar"].dtype.kind == "f"

    @pytest.mark.parametrize("data", [[1, 2], ["1", "2"], ["1", 2], [1, "2"]])
    def test_update_integer_dims(
        self, debug_caplog, model_data_builder: ModelDataBuilder, data
    ):
        new_idx = pd.Index(data, name="bar")
        new_param = pd.DataFrame({"my_data": [True, False]}, index=new_idx).to_xarray()
        model_data_builder.math = model_data_builder.math.update(
            {"dimensions": {"bar": {"dtype": "integer", "iterator": "i"}}}
        )
        updated_ds = model_data_builder._update_dtypes(new_param.coords, "foo")

        assert (
            "foo | dimensions | Updating values of `bar` to integer type"
            in debug_caplog.text
        )
        assert updated_ds["bar"].dtype.kind == "i"

    @pytest.mark.parametrize(
        ("data", "dtype"), [(["1", 2], "integer"), ([1.0, "2.0"], "float")]
    )
    def test_update_numeric_dims_in_model_data(
        self, debug_caplog, model_data_builder: ModelDataBuilder, data, dtype
    ):
        new_idx = pd.Index(data, name="bar")
        new_param = pd.DataFrame({"num_data": [True, False]}, index=new_idx).to_xarray()
        model_data_builder.math = model_data_builder.math.update(
            {"dimensions": {"bar": {"dtype": dtype, "iterator": "i"}}}
        )
        model_data_builder._add_to_dataset(new_param, "foo")

        assert (
            f"foo | dimensions | Updating values of `bar` to {dtype} type"
            in debug_caplog.text
        )
        assert model_data_builder.dataset.coords["bar"].dtype.kind == dtype[0]

    @pytest.mark.parametrize(
        "data", [["foo", 2], [1.0, "foo"], ["foo", "bar"], ["Y1", "Y2"]]
    )
    def test_update_numeric_dims_no_update(
        self, debug_caplog, model_data_builder: ModelDataBuilder, data
    ):
        new_idx = pd.Index(data, name="bar")
        new_param = pd.DataFrame({"ts_data": [True, False]}, index=new_idx).to_xarray()
        model_data_builder.math = model_data_builder.math.update(
            {"dimensions": {"bar": {"dtype": "string", "iterator": "i"}}}
        )
        updated_ds = model_data_builder._update_dtypes(new_param, "foo")

        assert (
            "foo | dimensions | Updating values of `bar` to string type"
            not in debug_caplog.text
        )
        assert updated_ds["bar"].dtype.kind == "O"

    @pytest.mark.parametrize(
        ("coords", "new_coords"),
        [(["foobar", "baz"], ["baz"]), (["bazfoo", "baz"], ["bazfoo", "baz"])],
    )
    def test_log_param_updates_new_coord(
        self,
        debug_caplog,
        model_data_builder: ModelDataBuilder,
        simple_da: xr.DataArray,
        coords,
        new_coords,
    ):
        model_data_builder.dataset["orig"] = simple_da
        new_param = simple_da.to_series().rename_axis(index=coords).to_xarray()
        model_data_builder.math = model_data_builder.math.update(
            {"dimensions": {dim: {"dtype": "float", "iterator": "i"}} for dim in coords}
        )
        model_data_builder._log_input_data_updates("foo", new_param)
        for coord in new_coords:
            assert (
                f"(Model inputs, foo) | Adding a new dimension to the model: {coord}"
                in debug_caplog.text
            )

    @pytest.mark.parametrize(
        ("index", "new_items"),
        [
            (("hello", 10), [("foobar", "hello")]),
            (("hello", 30), [("foobar", "hello"), ("foobaz", 30)]),
        ],
    )
    def test_log_param_extends_coord(
        self,
        debug_caplog,
        model_data_builder: ModelDataBuilder,
        simple_da: xr.DataArray,
        index,
        new_items,
    ):
        model_data_builder.dataset["orig"] = simple_da
        new_param = (
            pd.concat([simple_da.to_series(), pd.Series({index: [False, 1]})])
            .rename_axis(index=simple_da.dims)
            .to_xarray()
        )
        model_data_builder._log_input_data_updates("foo", new_param)
        for item in new_items:
            coord_name, val = item
            val = f"'{val}'" if isinstance(val, str) else val
            assert (
                f"(Model inputs, foo) | Adding a new value to the `{coord_name}` model coordinate: [{val}]"
                in debug_caplog.text
            )

    def test_log_param_no_logging_message(
        self,
        debug_caplog,
        model_data_builder: ModelDataBuilder,
        simple_da: xr.DataArray,
    ):
        model_data_builder.dataset["orig"] = simple_da
        new_param = simple_da.copy()
        model_data_builder._log_input_data_updates("foo", new_param)

        assert "(Model inputs, foo) | Adding" not in debug_caplog.text

    def test_raise_error_on_transmission_tech_in_node(
        self, model_data_builder: ModelDataBuilder
    ):
        tech_def = {
            "tech1": {"base_tech": "supply"},
            **{
                f"tech{num}": {"base_tech": "transmission", "other_param": 1}
                for num in [2, 3]
            },
        }
        with pytest.raises(exceptions.ModelError) as excinfo:
            model_data_builder._raise_error_on_transmission_tech_def(
                CalliopeTechs.model_validate(tech_def), "foo"
            )
        assert check_error_or_warning(
            excinfo,
            "(nodes, foo) | Transmission techs cannot be directly defined at nodes; they will be automatically assigned to nodes based on `link_to` and `link_from` for: ['tech2', 'tech3']",
        )


class TestTopLevelParams:
    @pytest.fixture
    def run_and_test(self, model_data_builder_w_params):
        def _run_and_test(in_dict, out_dict, dims):
            model_data_builder_w_params.model_definition = (
                model_data_builder_w_params.model_definition.update(
                    {"data_definitions.my_val": in_dict}
                )
            )
            model_data_builder_w_params.add_top_level_data_definitions()

            _data = pd.Series(out_dict).rename_axis(index=dims)
            if isinstance(_data.index, pd.DatetimeIndex):
                _data.index.freq = "h"
            to_check = model_data_builder_w_params.dataset.my_val.to_series().dropna()
            pd.testing.assert_series_equal(
                to_check.sort_index(),
                _data.sort_index(),
                check_dtype=False,
                check_names=False,
                check_exact=False,
                check_index_type=False,
            )

        return _run_and_test

    def test_parameter_already_exists(self):
        with pytest.warns(exceptions.ModelWarning) as excinfo:
            build_model({"data_definitions.flow_out_eff": 1}, "simple_supply,two_hours")
        assert check_error_or_warning(
            excinfo,
            "Model input data with this name has already been defined in a data table or at a node/tech level.",
        )

    @pytest.mark.parametrize("val", [1, 1.0, np.inf, "foo"])
    def test_top_level_param_single_val(self, val):
        model = build_model({"data_definitions.my_val": val}, "simple_supply,two_hours")
        assert model.inputs.my_val == xr.DataArray(val)

    @pytest.mark.parametrize("val", [None, np.nan])
    def test_top_level_param_single_val_cleaned_out_in_preprocessing(self, val):
        model = build_model({"data_definitions.my_val": val}, "simple_supply,two_hours")
        assert "my_val" not in model.inputs

    @pytest.mark.parametrize("val", [1, 1.0, np.inf, "foo"])
    def test_top_level_param_single_data_single_known_dim(self, val, run_and_test):
        run_and_test(
            {"data": val, "index": ["test_supply_elec"], "dims": "techs"},
            {"test_supply_elec": val},
            "techs",
        )

    def test_top_level_param_multi_data_single_known_dim(self, run_and_test):
        run_and_test(
            {
                "data": [1, "foo"],
                "index": ["test_supply_elec", "test_demand_elec"],
                "dims": "techs",
            },
            {"test_supply_elec": 1, "test_demand_elec": "foo"},
            "techs",
        )

    def test_top_level_param_single_data_multi_known_dim(self, run_and_test):
        run_and_test(
            {
                "data": 10,
                "index": [
                    ["electricity", "test_supply_elec"],
                    ["electricity", "test_demand_elec"],
                ],
                "dims": ["carriers", "techs"],
            },
            {
                ("electricity", "test_supply_elec"): 10,
                ("electricity", "test_demand_elec"): 10,
            },
            ["carriers", "techs"],
        )

    def test_top_level_param_multi_data_multi_known_dim(self, run_and_test):
        with pytest.warns(exceptions.ModelWarning) as warninfo:
            run_and_test(
                {
                    "data": [10, 20],
                    "index": [["a", "test_supply_elec"], ["b", "test_demand_elec"]],
                    "dims": ["nodes", "techs"],
                },
                {("a", "test_supply_elec"): 10, ("b", "test_demand_elec"): 20},
                ["nodes", "techs"],
            )
        assert check_error_or_warning(
            warninfo,
            "This input data will only take effect if you have already defined the following combinations of techs at nodes in your model definition: [('a', 'test_supply_elec') ('b', 'test_demand_elec')]",
        )

    def test_top_level_param_unknown_dim_only(self, debug_caplog, run_and_test):
        run_and_test({"data": 10, "index": ["foo"], "dims": "bar"}, {"foo": 10}, "bar")
        assert (
            "(Model inputs, my_val) | Adding a new dimension to the model: bar"
            in debug_caplog.text
        )

    def test_top_level_param_multi_unknown_dim(self, debug_caplog, run_and_test):
        run_and_test(
            {"data": 10, "index": [["foo", "foobar"]], "dims": ["bar", "baz"]},
            {("foo", "foobar"): 10},
            ["bar", "baz"],
        )
        assert (
            "(Model inputs, my_val) | Adding a new dimension to the model: bar"
            in debug_caplog.text
        )
        assert (
            "(Model inputs, my_val) | Adding a new dimension to the model: baz"
            in debug_caplog.text
        )

    def test_top_level_param_unknown_dim_mixed(self, debug_caplog, run_and_test):
        run_and_test(
            {
                "data": 10,
                "index": [["test_supply_elec", "foobar"]],
                "dims": ["techs", "baz"],
            },
            {("test_supply_elec", "foobar"): 10},
            ["techs", "baz"],
        )
        assert (
            "(Model inputs, my_val) | Adding a new dimension to the model: baz"
            in debug_caplog.text
        )

    def test_top_level_param_timeseries(self, debug_caplog, run_and_test):
        run_and_test(
            {"data": 10, "index": ["2005-01-01"], "dims": ["timesteps"]},
            {pd.to_datetime("2005-01-01"): 10},
            "timesteps",
        )
        assert (
            "(Model inputs, my_val) | dimensions | Updating values of `timesteps` to datetime type"
            in debug_caplog.text
        )

    @pytest.mark.filterwarnings(
        "ignore:(?s).*Operational mode requires the same timestep resolution:calliope.exceptions.ModelWarning"
    )
    def test_top_level_param_extend_dim_vals(
        self, debug_caplog, run_and_test, model_data_builder_w_params
    ):
        # We do this test with timesteps as all other dimension elements are filtered out if there is no matching True element in `active`
        run_and_test(
            {"data": 10, "index": ["d"], "dims": ["nodes"]}, {"d": 10}, "nodes"
        )
        assert (
            "(Model inputs, my_val) | Adding a new value to the `nodes` model coordinate: ['d']"
            in debug_caplog.text
        )


class TestActiveFalse:
    """Test removal of techs, nodes, links, and transmission techs
    with the ``active: False`` configuration option.

    """

    def test_tech_active_false_retain_inactive(self):
        overrides = {"techs.test_storage.active": False}

        model = build_model(
            overrides, "simple_storage,two_hours,investment_costs", retain_inactive=True
        )

        # Ensure deactivated tech is still there
        assert "test_storage" in model.inputs.coords["techs"].values

    def test_tech_active_false_drop_deactivated(self, debug_caplog):
        overrides = {"techs.test_storage.active": False}

        model = build_model(
            overrides,
            "simple_storage,two_hours,investment_costs",
            retain_inactive=False,
        )

        # Ensure what should be gone is gone
        assert "test_storage" not in model.inputs.coords["techs"].values

        # Ensure warnings were raised
        assert (
            "Deleting techs values as they are not defined anywhere in the model: {'test_storage'}"
            in debug_caplog.text
        )

    def test_node_active_false_retain_inactive(self):
        overrides = {"nodes.b.active": False}

        model = build_model(
            overrides, "simple_storage,two_hours,investment_costs", retain_inactive=True
        )

        # Ensure deactivated node is still there
        assert "b" in model.inputs.coords["nodes"].values

    def test_node_active_false_drop_deactivated(self, debug_caplog):
        overrides = {"nodes.b.active": False}

        model = build_model(
            overrides,
            "simple_storage,two_hours,investment_costs",
            retain_inactive=False,
        )

        # Ensure what should be gone is gone
        assert "b" not in model.inputs.coords["nodes"].values
        # Ensure warnings were raised
        assert (
            "Deleting nodes values as they are not defined anywhere in the model: {'b'}"
            in debug_caplog.text
        )

    def test_node_tech_active_false_retain_inactive(self, dummy_int):
        overrides = {
            "nodes.b.techs.test_storage": {
                "active": False,
                "foo": dummy_int,
                "cost_flow_cap.data": dummy_int,
            }
        }
        model = build_model(
            overrides, "simple_storage,two_hours,investment_costs", retain_inactive=True
        )

        # Ensure what should be gone is gone
        assert model.inputs.foo.sel(techs="test_storage", nodes="b") == dummy_int
        assert (
            model.inputs.cost_flow_cap.sel(techs="test_storage", nodes="b") == dummy_int
        )

    def test_node_tech_active_false_drop_deactivated(self, debug_caplog, dummy_int):
        overrides = {
            "nodes.b.techs.test_storage": {
                "active": False,
                "foo": dummy_int,
                "cost_flow_cap.data": dummy_int,
            }
        }
        model = build_model(
            overrides,
            "simple_storage,two_hours,investment_costs",
            retain_inactive=False,
        )

        # Ensure what should be gone is gone
        assert "foo" not in model.inputs
        assert model.inputs.cost_flow_cap.sel(techs="test_storage", nodes="b").isnull()
        assert re.search(r"Deleting empty input data: \[.*'foo'.*\]", debug_caplog.text)

    def test_link_active_false_retain_inactive(self):
        overrides = {"templates.test_transmission.active": False}
        model = build_model(
            overrides, "simple_storage,two_hours,investment_costs", retain_inactive=True
        )

        # Ensure what should be gone is gone
        assert (model.inputs.base_tech == "transmission").any()

    def test_link_active_false_drop_deactivated(self, debug_caplog):
        overrides = {"templates.test_transmission.active": False}
        model = build_model(
            overrides,
            "simple_storage,two_hours,investment_costs",
            retain_inactive=False,
        )

        # Ensure what should be gone is gone
        assert not (model.inputs.base_tech == "transmission").any()

        # Ensure warnings were raised (set ordering is not deterministic)
        assert re.search(
            r"Deleting techs values as they are not defined anywhere in the model: "
            r"\{(?=.*'test_link_a_b_heat')(?=.*'test_link_a_b_elec').*\}",
            debug_caplog.text,
        )


class TestModelDataCleaner:
    def test_clean_data_from_undefined_members(
        self, debug_caplog, model_data_cleaner: ModelDataCleaner
    ):
        model_data_cleaner.dataset = xr.Dataset(
            {
                "active": True,
                "carrier_in": (
                    pd.Series(
                        {
                            ("A", "foo", "c1"): True,
                            ("B", "bar", "c2"): np.nan,
                            ("C", "foo", "c1"): True,
                        }
                    )
                    .rename_axis(index=["nodes", "techs", "carriers"])
                    .to_xarray()
                ),
                "carrier_out": (
                    pd.Series(
                        {
                            ("A", "foo", "c2"): True,
                            ("B", "bar", "c1"): np.nan,
                            ("C", "foo", "c2"): True,
                        }
                    )
                    .rename_axis(index=["nodes", "techs", "carriers"])
                    .to_xarray()
                ),
                "will_remain": (
                    pd.Series({"foo": 1, "bar": 2})
                    .rename_axis(index="techs")
                    .to_xarray()
                ),
                "will_delete": (
                    pd.Series({"foo": np.nan, "bar": 2})
                    .rename_axis(index="techs")
                    .to_xarray()
                ),
                "will_delete_2": (
                    pd.Series({("foo", "B"): 2})
                    .rename_axis(index=["techs", "nodes"])
                    .to_xarray()
                ),
            }
        )

        model_data_cleaner.clean_data_from_undefined_members()

        assert (
            "Deleting techs values as they are not defined anywhere in the model: {'bar'}"
            in debug_caplog.text
        )
        assert (
            "Deleting nodes values as they are not defined anywhere in the model: {'B'}"
            in debug_caplog.text
        )
        assert (
            "Deleting empty input data: ['will_delete', 'will_delete_2']"
            in debug_caplog.text
        )

        assert "will_delete" not in model_data_cleaner.dataset
        assert "will_delete_2" not in model_data_cleaner.dataset
        assert model_data_cleaner.dataset["will_remain"].item() == 1
        assert set(model_data_cleaner.dataset.techs.values) == {"foo"}
        assert set(model_data_cleaner.dataset.nodes.values) == {"A", "C"}
        assert model_data_cleaner.dataset["active"].dtype.kind == "b"

    @pytest.mark.parametrize(
        ("existing_distance", "expected_distance"), [(np.nan, 343.834), (1, 1)]
    )
    def test_add_link_distances_missing_distance(
        self,
        debug_caplog,
        model_data_cleaner: ModelDataCleaner,
        existing_distance,
        expected_distance,
    ):
        model_data_cleaner.clean_data_from_undefined_members()
        model_data_cleaner.dataset["latitude"] = (
            pd.Series({"a": 51.507222, "b": 48.8567})
            .rename_axis(index="nodes")
            .to_xarray()
        )
        model_data_cleaner.dataset["longitude"] = (
            pd.Series({"a": -0.1275, "b": 2.3508})
            .rename_axis(index="nodes")
            .to_xarray()
        )
        model_data_cleaner.dataset["distance"] = (
            pd.Series({"test_link_a_b_elec": existing_distance})
            .rename_axis(index="techs")
            .to_xarray()
        )

        model_data_cleaner.add_link_distances()
        assert "Any missing link distances automatically computed" in debug_caplog.text
        assert model_data_cleaner.dataset["distance"].sel(
            techs="test_link_a_b_elec"
        ).item() == pytest.approx(expected_distance)

    @pytest.mark.parametrize(("unit", "expected"), [("m", 343834), ("km", 343.834)])
    def test_add_link_distances_no_da(
        self, debug_caplog, model_data_cleaner: ModelDataCleaner, unit, expected
    ):
        new_config = model_data_cleaner.config.update({"distance_unit": unit})
        model_data_cleaner.config = new_config
        model_data_cleaner.clean_data_from_undefined_members()
        model_data_cleaner.dataset["latitude"] = (
            pd.Series({"A": 51.507222, "B": 48.8567})
            .rename_axis(index="nodes")
            .to_xarray()
        )
        model_data_cleaner.dataset["longitude"] = (
            pd.Series({"A": -0.1275, "B": 2.3508})
            .rename_axis(index="nodes")
            .to_xarray()
        )
        del model_data_cleaner.dataset["distance"]

        model_data_cleaner.add_link_distances()
        assert "Link distance matrix automatically computed" in debug_caplog.text
        assert (
            model_data_cleaner.dataset["distance"].dropna("techs")
            == pytest.approx(expected)
        ).all()

    def test_add_link_distances_no_latlon(
        self, debug_caplog, model_data_cleaner: ModelDataCleaner
    ):
        model_data_cleaner.clean_data_from_undefined_members()
        model_data_cleaner.add_link_distances()
        assert "Link distances will not be computed automatically" in debug_caplog.text

    def test_add_colors_no_init_da(
        self, debug_caplog, model_data_cleaner: ModelDataCleaner
    ):
        model_data_cleaner.clean_data_from_undefined_members()
        model_data_cleaner.add_colors()
        assert "Building technology color" in debug_caplog.text
        np.testing.assert_array_equal(
            model_data_cleaner.dataset["color"].values,
            ["#19122b", "#17344c", "#185b48", "#3c7632"],
        )

    def test_add_colors_full_init_da(
        self, debug_caplog, model_data_cleaner: ModelDataCleaner
    ):
        model_data_cleaner.clean_data_from_undefined_members()
        model_data_cleaner.dataset["color"] = xr.DataArray(
            ["#123", "#654", "#321", "#456"], dims=("techs",)
        )
        color_da_copy = model_data_cleaner.dataset["color"].copy()
        model_data_cleaner.add_colors()
        assert "technology color" not in debug_caplog.text
        assert model_data_cleaner.dataset["color"].equals(color_da_copy)

    def test_add_colors_partial_init_da(
        self, debug_caplog, model_data_cleaner: ModelDataCleaner
    ):
        model_data_cleaner.clean_data_from_undefined_members()
        model_data_cleaner.dataset["color"] = pd.Series(
            ["#123", np.nan, "#321", "#456"],
            index=model_data_cleaner.dataset.techs.to_index(),
        ).to_xarray()

        model_data_cleaner.add_colors()
        assert "Filling missing technology color" in debug_caplog.text
        np.testing.assert_array_equal(
            model_data_cleaner.dataset["color"].values,
            ["#123", "#17344c", "#321", "#456"],
        )


class TestSubset:
    """Test subsetting of model data."""

    @pytest.fixture
    def model_data_cleaner_with_int_dim(self, model_data_cleaner_with_def_matrix):
        time_da = pd.Series(1, index=pd.Index(range(6), dtype=int, name="int_dim"))
        model_data_cleaner_with_def_matrix.dataset["int_dim_data"] = time_da.to_xarray()

        model_data_cleaner_with_def_matrix.math = (
            model_data_cleaner_with_def_matrix.math.update(
                {
                    "dimensions.int_dim": {
                        "dtype": "integer",
                        "ordered": True,
                        "iterator": "id",
                    }
                }
            )
        )
        return model_data_cleaner_with_def_matrix

    def test_subset_time(self, model_data_cleaner_with_def_matrix: ModelDataCleaner):
        """Subsetting time dimension works as expected as a time slice"""
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"subset": {"timesteps": ["2005-01-01", "2005-01-02"]}}
            )
        )
        model_data_cleaner_with_def_matrix._subset_dims()
        expected = pd.date_range(
            "2005-01-01", "2005-01-02 23:59", freq="h", name="timesteps"
        )
        pd.testing.assert_index_equal(
            model_data_cleaner_with_def_matrix.dataset.timesteps.to_index(), expected
        )

    def test_subset_nodes(
        self,
        model_data_cleaner_with_def_matrix: ModelDataCleaner,
        model_data_builder_built_data,
    ):
        """Subsetting node dimension works as expected as an intersection with the subset list."""
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"subset": {"nodes": ["a"], "timesteps": None}}
            )
        )
        model_data_cleaner_with_def_matrix._subset_dims()
        # no change in time subset
        expected = model_data_builder_built_data.timesteps.to_index()
        pd.testing.assert_index_equal(
            model_data_cleaner_with_def_matrix.dataset.timesteps.to_index(),
            expected,
            exact=False,
        )
        # only a change in node subset
        pd.testing.assert_index_equal(
            model_data_cleaner_with_def_matrix.dataset.nodes.to_index(),
            pd.Index(["a"], name="nodes"),
            exact=False,
        )

    def test_subset_time_and_nodes(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """Subsetting two dimensions works as expected."""
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"subset": {"timesteps": ["2005-01-01", "2005-01-02"], "nodes": ["a"]}}
            )
        )
        model_data_cleaner_with_def_matrix._subset_dims()
        expected = pd.date_range(
            "2005-01-01", "2005-01-02 23:59", freq="h", name="timesteps"
        )
        pd.testing.assert_index_equal(
            model_data_cleaner_with_def_matrix.dataset.timesteps.to_index(),
            expected,
            exact=False,
        )
        pd.testing.assert_index_equal(
            model_data_cleaner_with_def_matrix.dataset.nodes.to_index(),
            pd.Index(["a"], name="nodes"),
            exact=False,
        )

    def test_numeric_ordered(self, model_data_cleaner_with_int_dim):
        """Subsetting an integer, ordered dimension uses a slicer."""
        model_data_cleaner_with_int_dim.config = (
            model_data_cleaner_with_int_dim.config.update(
                {"subset": {"int_dim": [1, 3]}}
            )
        )
        model_data_cleaner_with_int_dim._subset_dims()
        assert (model_data_cleaner_with_int_dim.dataset.int_dim == [1, 2, 3]).all()

    def test_numeric_unordered(self, model_data_cleaner_with_int_dim):
        """Subsetting an integer, unordered dimension uses an intersection with the subset list."""
        model_data_cleaner_with_int_dim.math = (
            model_data_cleaner_with_int_dim.math.update(
                {"dimensions.int_dim": {"ordered": False}}
            )
        )
        model_data_cleaner_with_int_dim.config = (
            model_data_cleaner_with_int_dim.config.update(
                {"subset": {"int_dim": [1, 3]}}
            )
        )
        model_data_cleaner_with_int_dim._subset_dims()
        assert (model_data_cleaner_with_int_dim.dataset.int_dim == [1, 3]).all()

    def test_subset_undefined_dim(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner, debug_caplog
    ):
        """Subsetting an undefined dimensions does nothing but logs a debug message."""
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"subset": {"undefined": ["foo"]}}
            )
        )
        model_data_cleaner_with_def_matrix._subset_dims()
        assert "undefined" not in model_data_cleaner_with_def_matrix.dataset.dims
        assert (
            "Skipping subsetting for undefined dimension: undefined"
            in debug_caplog.text
        )


class TestDataTableBuilding:
    @pytest.fixture(
        scope="class",
        params=[
            [
                "techs_nodes_parameters_timeseries",
                "techs_and_nodes_no_ts",
                "techs_parameters_timeseries",
            ],
            [
                "techs_parameters_timeseries",
                "techs_and_nodes_no_ts",
                "techs_nodes_parameters_timeseries",
            ],
            [
                "techs_and_nodes_no_ts",
                "techs_parameters_timeseries",
                "techs_nodes_parameters_timeseries",
            ],
        ],
    )
    @classmethod
    def diff_dim_tables(cls, request, minimal_test_model_path, config, math):
        """
        Create a ModelDataBuilder with data tables that have parameters defined over different dimensions,
        to test that loading works correctly regardless of the order in which they are defined.
        """
        techs_and_nodes = pd.DataFrame(
            {("test_supply_elec", "a", "dummy_param"): 5},
            index=pd.to_datetime(["2005-01-01 00", "2005-01-01 01", "2005-01-01 02"]),
        ).rename_axis(columns=["techs", "nodes", "inputs"])
        techs_and_nodes_no_ts = pd.DataFrame(
            {("test_supply_elec", "a"): 10}, index=["dummy_param_2"]
        ).rename_axis(columns=["techs", "nodes"], index="inputs")
        techs_only = pd.DataFrame(
            {
                ("test_supply_plus", "dummy_param"): 1,
                ("test_demand_elec", "dummy_param_2"): 2,
            },
            index=pd.to_datetime(["2005-01-01 00", "2005-01-01 01", "2005-01-01 02"]),
        ).rename_axis(columns=["techs", "inputs"])
        data_table_dict = {
            "techs_nodes_parameters_timeseries": {
                "columns": ["techs", "nodes", "inputs"],
                "table": "techs_and_nodes",
                "rows": "timesteps",
            },
            "techs_and_nodes_no_ts": {
                "columns": ["techs", "nodes"],
                "table": "techs_and_nodes_no_ts",
                "rows": "inputs",
            },
            "techs_parameters_timeseries": {
                "columns": ["techs", "inputs"],
                "table": "techs_only",
                "rows": "timesteps",
            },
        }
        ordered_dict = {key: data_table_dict[key] for key in request.param}
        data_table_def = CalliopeDataTables.model_validate(ordered_dict)
        data_table_dfs = {
            "techs_and_nodes": techs_and_nodes,
            "techs_and_nodes_no_ts": techs_and_nodes_no_ts,
            "techs_only": techs_only,
        }
        model_def = prepare_model_definition(
            io.read_rich_yaml(minimal_test_model_path),
            scenario="simple_supply_and_supply_plus,two_hours",
            definition_path=minimal_test_model_path,
        )
        data_tables_ = [
            data_tables.DataTable(
                table, table_dict, data_table_dfs, minimal_test_model_path
            )
            for table, table_dict in data_table_def.root.items()
        ]
        return ModelDataBuilder(
            config.init, model_def.definition, math, tables=data_tables_
        )

    def test_different_dims_ts_in_both(self, diff_dim_tables):
        """When loading the same parameter for different techs in different files, one indexed over nodes and the other expected to be broadcast over all nodes, the data is loaded correctly."""
        to_check = diff_dim_tables.dataset.dummy_param
        assert (to_check.sel(techs="test_supply_elec", nodes="a") == 5).all()
        assert to_check.sel(techs="test_supply_elec", nodes="b").isnull().all()
        assert (to_check.sel(techs="test_supply_plus") == 1).all()

    def test_different_dims_ts_in_one(self, diff_dim_tables):
        """When loading the same parameter with and without timeseries data, data is broadcast as expected."""
        to_check = diff_dim_tables.dataset.dummy_param_2
        assert (to_check.sel(techs="test_supply_elec", nodes="a") == 10).all()
        assert (to_check.sel(techs="test_supply_elec", nodes="b").isnull()).all()
        assert (to_check.sel(techs="test_demand_elec") == 2).all()


class TestBaseAttributesFromDataTables:
    """Base attributes (`active`, `base_tech`, `one_way`, `link_from`, `link_to`) can be defined in data tables and/or YAML.

    YAML takes precedence over data tables and later data tables take precedence over earlier ones.
    Test variants are defined in `base_attrs_from_data_tables/{test_name}.yaml`.
    """

    @staticmethod
    def _load_variants(test_name: str) -> list:
        """Load test variants from `{test_name}.yaml`, with each variant ID as its pytest param ID."""
        variants = io.read_rich_yaml(
            Path(__file__).parent / "base_attrs_from_data_tables" / f"{test_name}.yaml"
        )
        return [
            pytest.param(variant, id=name)
            for name, variant in variants.as_dict().items()
        ]

    @pytest.fixture(scope="class")
    @classmethod
    def build_dataset(cls, minimal_test_model_path):
        """Build a dataset from the minimal test model with a test variant applied.

        The variant `overrides` are applied as an override dictionary.
        Each of the variant `data_table_dfs` is a list of records, loaded as an in-memory dataframe indexed over the `rows` of the data table referencing it.
        """

        def _build_dataset(variant: dict) -> xr.Dataset:
            override = variant["overrides"]
            dfs = {
                table["table"]: pd.DataFrame(
                    variant["data_table_dfs"][table["table"]]
                ).set_index(table["rows"])
                for table in override.get("data_tables", {}).values()
            }
            model_def = prepare_model_definition(
                io.read_rich_yaml(minimal_test_model_path),
                scenario="simple_supply,two_hours",
                override_dict=override,
                definition_path=minimal_test_model_path,
            )
            math = model_math.build_math(
                model_math.get_math_priority(model_def.config.init),
                model_def.math.init.model_dump(),
            )
            tables_ = [
                data_tables.DataTable(name, table, dfs, minimal_test_model_path)
                for name, table in model_def.definition.data_tables.root.items()
            ]
            builder = ModelDataBuilder(
                model_def.config.init, model_def.definition, math, tables_
            )
            builder.build()
            return builder.dataset

        return _build_dataset

    @pytest.mark.parametrize("variant", _load_variants("test_tech_attrs"))
    def test_tech_attrs(self, build_dataset, variant):
        """Tech-level base attributes are passed through from any combination of data tables and YAML."""
        ds = build_dataset(variant)

        tech_ds = ds.sel(techs="test_link_a_b_elec")
        assert {k: tech_ds[k].item() for k in variant["expected"]} == variant[
            "expected"
        ]
        assert tech_ds.active.notnull().all()

    def test_tech_attrs_over_nodes_fails(self, build_dataset):
        """Tech-level base attributes cannot be defined over the `nodes` dimension."""
        with pytest.raises(exceptions.ModelError) as excinfo:
            build_dataset(
                {
                    "data_table_dfs": {
                        "table_1": [
                            {
                                "nodes": "a",
                                "techs": "test_link_a_b_elec",
                                "link_from": "a",
                            }
                        ]
                    },
                    "overrides": {
                        "data_tables": {
                            "table_1": {
                                "table": "table_1",
                                "rows": ["nodes", "techs"],
                                "columns": "inputs",
                            }
                        }
                    },
                }
            )

        assert check_error_or_warning(
            excinfo,
            "Cannot define transmission technology data over the `nodes` dimension",
        )

    @pytest.mark.parametrize("variant", _load_variants("test_active"))
    def test_active(self, build_dataset, variant):
        """`active` is passed through from any combination of data tables and YAML, over techs or nodes and techs."""
        ds = build_dataset(variant)

        assert (
            ds.active.sel(techs="test_supply_elec").to_series().to_dict()
            == variant["expected"]
        )

    @staticmethod
    def _build_tx_node_table_model(
        *,
        nodes_table_first: bool = True,
        retain_inactive: bool = False,
        include_dangling: bool = True,
        nodes_active: dict[str, bool] | None = None,
    ):
        node_cols: dict[str, dict] = {
            "latitude": {"supply_node": 52.0, "tx_node": 52.01, "demand_node": 52.02},
            "longitude": {"supply_node": 4.35, "tx_node": 4.36, "demand_node": 4.37},
        }
        if include_dangling:
            node_cols["latitude"]["unused_node"] = 52.03
            node_cols["longitude"]["unused_node"] = 4.38
        if nodes_active is not None:
            node_cols["active"] = nodes_active
        nodes_base_info = pd.DataFrame(node_cols).rename_axis(index="nodes")

        techs_at_nodes = pd.DataFrame(
            {
                "flow_cap_max": {("supply_node", "heat_supply"): 100.0},
                "sink_use_equals": {("demand_node", "heat_demand"): 10.0},
            }
        )
        techs_at_nodes.index = pd.MultiIndex.from_tuples(
            techs_at_nodes.index, names=["nodes", "techs"]
        )

        link_rows = {
            "base_tech": {"link1": "transmission", "link2": "transmission"},
            "link_from": {"link1": "supply_node", "link2": "tx_node"},
            "link_to": {"link1": "tx_node", "link2": "demand_node"},
            "flow_cap_max": {"link1": 100.0, "link2": 100.0},
        }
        techs_cfg = {
            "heat_supply": {"base_tech": "supply", "carrier_out": "heat"},
            "heat_demand": {"base_tech": "demand", "carrier_in": "heat"},
            "link1": {"carrier_in": "heat", "carrier_out": "heat"},
            "link2": {"carrier_in": "heat", "carrier_out": "heat"},
        }
        if include_dangling:
            link_rows["base_tech"]["dangling"] = "transmission"
            link_rows["link_from"]["dangling"] = "supply_node"
            link_rows["link_to"]["dangling"] = "ghost_node"
            link_rows["flow_cap_max"]["dangling"] = 50.0
            techs_cfg["dangling"] = {"carrier_in": "heat", "carrier_out": "heat"}
        links = pd.DataFrame(link_rows).rename_axis(index="techs")

        ts_df = pd.DataFrame(
            {"demand_node": [10.0, 10.0]},
            index=pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00"]),
        ).rename_axis(index="timesteps")

        node_tbl = {"table": "nodes_base_info", "rows": "nodes", "columns": "inputs"}
        tables_cfg: dict[str, dict] = (
            {"nodes_base_info": node_tbl} if nodes_table_first else {}
        )
        tables_cfg["techs_at_nodes"] = {
            "table": "techs_at_nodes",
            "rows": ["nodes", "techs"],
            "columns": "inputs",
        }
        tables_cfg["links"] = {"table": "links", "rows": "techs", "columns": "inputs"}
        if not nodes_table_first:
            tables_cfg["nodes_base_info"] = node_tbl
        tables_cfg["demand_ts"] = {
            "table": "ts_df",
            "rows": "timesteps",
            "columns": "nodes",
            "add_dims": {"techs": "heat_demand", "inputs": "sink_use_equals"},
        }
        model_def = {
            "config": {
                "init": {
                    "name": "tx_node_tables",
                    "calliope_version": "0.7.0",
                    "retain_inactive": retain_inactive,
                }
            },
            "techs": techs_cfg,
            "data_tables": tables_cfg,
        }
        return calliope.read_dict(
            model_def,
            data_table_dfs={
                "nodes_base_info": nodes_base_info,
                "techs_at_nodes": techs_at_nodes,
                "links": links,
                "ts_df": ts_df,
            },
        )

    @pytest.mark.parametrize("nodes_table_first", [True, False])
    @pytest.mark.parametrize("retain_inactive", [False, True])
    def test_transmission_only_node_from_data_tables(
        self, nodes_table_first: bool, retain_inactive: bool
    ):
        """Transmission-only nodes defined in a node data table work without dummy local techs (#859)."""
        model = self._build_tx_node_table_model(
            nodes_table_first=nodes_table_first, retain_inactive=retain_inactive
        )
        assert "tx_node" in model.inputs.nodes.values
        assert model.inputs.active.sel(nodes="tx_node", techs="link1").item() is True
        assert model.inputs.active.sel(nodes="tx_node", techs="link2").item() is True
        assert model.inputs.distance.sel(techs="link1").item() > 0
        assert model.inputs.distance.sel(techs="link2").item() > 0
        if not retain_inactive:
            assert set(model.inputs.nodes.values) == {
                "supply_node",
                "tx_node",
                "demand_node",
            }
            assert "dangling" not in model.inputs.techs.values
        else:
            assert "unused_node" in model.inputs.nodes.values
            assert "dangling" in model.inputs.techs.values
            assert pd.isna(model.inputs.distance.sel(techs="dangling").item())

    def test_node_deactivation_from_data_table_deactivates_links_with_coords(self):
        """Deactivating a transmission node in a node data table deactivates its links and avoids KeyError in add_link_distances."""
        model = self._build_tx_node_table_model(
            include_dangling=False,
            nodes_active={"supply_node": True, "tx_node": False, "demand_node": True},
        )
        assert set(model.inputs.nodes.values) == {"supply_node", "demand_node"}
        assert set(model.inputs.techs.values) == {"heat_supply", "heat_demand"}


class TestResample:
    @pytest.fixture(params=["lookups", "parameters"])
    def model_data_cleaner_with_1_ts_da(
        self, request, model_data_cleaner_with_def_matrix
    ):
        model_data_cleaner_with_def_matrix.dataset["ts_data"] = xr.DataArray(
            [10, 1] * (len(model_data_cleaner_with_def_matrix.dataset.timesteps) // 2),
            dims=("timesteps",),
        )
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"resample": {"timesteps": "1D"}}
            )
        )

        def _model_data_cleaner(agg_method):
            model_data_cleaner_with_def_matrix.math = (
                model_data_cleaner_with_def_matrix.math.update(
                    {request.param: {"ts_data": {"resample_method": agg_method}}}
                )
            )
            return model_data_cleaner_with_def_matrix

        return _model_data_cleaner

    def test_resample(self, model_data_cleaner_with_def_matrix: ModelDataCleaner):
        """Resampling a datetime dimension works as expected."""
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"resample": {"timesteps": "1D"}}
            )
        )
        model_data_cleaner_with_def_matrix._resample_dims()
        expected = pd.date_range("2005-01-01", "2005-01-05", freq="D", name="timesteps")
        pd.testing.assert_index_equal(
            model_data_cleaner_with_def_matrix.dataset.timesteps.to_index(), expected
        )

    def test_resample_sum(self, model_data_cleaner_with_1_ts_da):
        """Resampling with sum should aggregate values."""
        cleaner = model_data_cleaner_with_1_ts_da("sum")
        cleaner._resample_dims()
        assert (cleaner.dataset["ts_data"] == 132).all()

    def test_resample_mean(self, model_data_cleaner_with_1_ts_da):
        """Resampling with mean should average values."""
        cleaner = model_data_cleaner_with_1_ts_da("mean")
        cleaner._resample_dims()
        assert (cleaner.dataset["ts_data"] == 5.5).all()

    def test_resample_first(self, model_data_cleaner_with_1_ts_da):
        """Resampling with first should take the first value."""
        cleaner = model_data_cleaner_with_1_ts_da("first")
        cleaner._resample_dims()
        assert (cleaner.dataset["ts_data"] == 10).all()

    def test_resample_fails_non_datetime(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """Cannot resample non-datetime dimensions"""
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"resample": {"nodes": "1D"}}
            )
        )
        with pytest.raises(exceptions.ModelError, match="Cannot resample"):
            model_data_cleaner_with_def_matrix._resample_dims()

    def test_resample_undefined_dim(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner, debug_caplog
    ):
        """Resampling an undefined dimensions does nothing but logs a debug message."""
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"resample": {"undefined": "1D"}}
            )
        )
        model_data_cleaner_with_def_matrix._resample_dims()
        assert "undefined" not in model_data_cleaner_with_def_matrix.dataset.dims
        assert (
            "Skipping resampling for undefined dimension: undefined"
            in debug_caplog.text
        )

    def test_resample_undefined_var(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner, timeseries_da
    ):
        """Resampling an undefined data array raises an error for lack of resampling method."""
        model_data_cleaner_with_def_matrix.dataset["foo"] = timeseries_da
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update(
                {"resample": {"timesteps": "1D"}}
            )
        )
        with pytest.raises(exceptions.ModelError, match="No resampling method defined"):
            model_data_cleaner_with_def_matrix._resample_dims()


class TestUpdateAndResample:
    def test_update_time_dimension_and_params(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert (
            "timestep_resolution"
            in model_data_cleaner_with_def_matrix.dataset.data_vars
        )
        assert (
            "timestep_weights" in model_data_cleaner_with_def_matrix.dataset.data_vars
        )

    def test_no_ts_dimension(self, model_data_cleaner: ModelDataCleaner):
        """If there is no timeseries dimension, raise an error."""
        model_data_cleaner.dataset = model_data_cleaner.dataset.drop_dims(
            "timesteps", errors="ignore"
        )
        with pytest.raises(
            exceptions.ModelError,
            match="Must define at least one timeseries data input in a Calliope model.",
        ):
            model_data_cleaner.update_and_resample_dimensions()

    def test_subset_update_runtime(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """Subsetting updates the runtime subset."""
        subset = {"timesteps": ["2005-01-01", "2005-01-02"]}
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update({"subset": subset})
        )
        assert model_data_cleaner_with_def_matrix.runtime.subset.root == {}
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert model_data_cleaner_with_def_matrix.runtime.subset.root == subset
        assert model_data_cleaner_with_def_matrix.dataset.timesteps.size == 48

    def test_subset_update_runtime_from_something(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """Subsetting _again_ updates the runtime subset _again_."""
        subset_1 = {"timesteps": ["2005-01-01", "2005-01-02"]}
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update({"subset": subset_1})
        )
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert model_data_cleaner_with_def_matrix.runtime.subset.root == subset_1
        assert model_data_cleaner_with_def_matrix.dataset.timesteps.size == 48

        subset_2 = {"timesteps": ["2005-01-01", "2005-01-01"]}
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update({"subset": subset_2})
        )
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert model_data_cleaner_with_def_matrix.runtime.subset.root == subset_2
        assert model_data_cleaner_with_def_matrix.dataset.timesteps.size == 24

    def test_resample_update_runtime(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """Resampling updates the runtime resample."""
        resample = {"timesteps": "1D"}
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update({"resample": resample})
        )
        assert model_data_cleaner_with_def_matrix.runtime.resample.root == {}
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert model_data_cleaner_with_def_matrix.runtime.resample.root == resample
        assert model_data_cleaner_with_def_matrix.dataset.timesteps.size == 2

    @pytest.mark.filterwarnings(
        "ignore:(?s).*Only one timestep defined. Inferring timestep resolution to be 1 hour:calliope.exceptions.ModelWarning"
    )
    def test_resample_update_runtime_from_something(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """Resampling _again_ updates the runtime resample _again_."""
        resample_1 = {"timesteps": "1D"}
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update({"resample": resample_1})
        )
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert model_data_cleaner_with_def_matrix.runtime.resample.root == resample_1
        assert model_data_cleaner_with_def_matrix.dataset.timesteps.size == 2

        resample_2 = {"timesteps": "2D"}
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update({"resample": resample_2})
        )
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert model_data_cleaner_with_def_matrix.runtime.resample.root == resample_2
        assert model_data_cleaner_with_def_matrix.dataset.timesteps.size == 1

    def test_runtime_not_instantiated(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """If not yet instantiated, inferred time params are added to dataset."""
        time_params = ["timestep_resolution", "timestep_weights"]
        model_data_cleaner_with_def_matrix.runtime = (
            model_data_cleaner_with_def_matrix.runtime.update({"instantiated": False})
        )
        model_data_cleaner_with_def_matrix.dataset = (
            model_data_cleaner_with_def_matrix.dataset.drop_vars(
                time_params, errors="ignore"
            )
        )
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert all(i in model_data_cleaner_with_def_matrix.dataset for i in time_params)

    def test_runtime_instantiated(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """If already instantiated, inferred time params are not added to dataset."""
        time_params = ["timestep_resolution", "timestep_weights"]
        model_data_cleaner_with_def_matrix.runtime = (
            model_data_cleaner_with_def_matrix.runtime.update({"instantiated": True})
        )
        model_data_cleaner_with_def_matrix.dataset = (
            model_data_cleaner_with_def_matrix.dataset.drop_vars(
                time_params, errors="ignore"
            )
        )
        model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
        assert all(
            i not in model_data_cleaner_with_def_matrix.dataset for i in time_params
        )

    def test_recluster_fails(
        self, model_data_cleaner_with_def_matrix: ModelDataCleaner
    ):
        """If already instantiated, inferred time params are not added to dataset."""
        model_data_cleaner_with_def_matrix.config = (
            model_data_cleaner_with_def_matrix.config.update({"time_cluster": "foo"})
        )
        model_data_cleaner_with_def_matrix.runtime = (
            model_data_cleaner_with_def_matrix.runtime.update({"time_cluster": "bar"})
        )
        with pytest.raises(
            exceptions.ModelError,
            match="Cannot change time clustering configuration at this stage.",
        ):
            model_data_cleaner_with_def_matrix.update_and_resample_dimensions()
