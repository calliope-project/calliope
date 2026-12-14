import logging

import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

import calliope
from calliope.preprocess import data_tables
from calliope.schemas import data_table_schema
from calliope.schemas.dimension_data_schema import CalliopeNodes, CalliopeTechs

from ..common.util import check_error_or_warning


@pytest.fixture(scope="class")
def data_dir(tmp_path_factory):
    filepath = tmp_path_factory.mktemp("data_tables")
    return filepath


@pytest.fixture(scope="class")
def generate_data_table_dict(data_dir):
    def _generate_data_table_dict(filename, df, rows, columns):
        filepath = data_dir / filename
        df.rename_axis(index=rows).to_csv(filepath)
        return data_table_schema.CalliopeDataTable.model_validate(
            {
                "table": filepath.as_posix(),
                "rows": rows,
                "columns": columns,
                "add_dims": {"inputs": "test_param"},
            }
        )

    return _generate_data_table_dict


class TestDataTableUtils:
    @pytest.fixture(scope="class")
    @classmethod
    def table_obj(cls, generate_data_table_dict):
        df = pd.Series({"bar": 0, "baz": 1})
        table_dict = generate_data_table_dict(
            "foo.csv", df, rows="test_row", columns=None
        )
        ds = data_tables.DataTable("ds_name", table_dict)
        return ds

    def test_name(self, table_obj):
        assert table_obj.name == "ds_name"

    def test_raise_error(self, data_dir, table_obj):
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            table_obj._raise_error("bar")
        assert check_error_or_warning(excinfo, "(data_tables, ds_name) | bar.")

    def test_log_message(self, caplog, data_dir, table_obj):
        caplog.set_level(logging.INFO)
        table_obj._log("bar", "info")
        assert "(data_tables, ds_name) | bar." in caplog.text

    @pytest.mark.parametrize(
        ("key", "expected"), [("rows", ["test_row"]), ("columns", None)]
    )
    def test_listify_if_defined(self, table_obj, key, expected):
        output = table_obj._listify_if_defined(key)
        if expected is None:
            assert output is expected
        else:
            assert output == expected

    @pytest.mark.parametrize(
        ("loaded", "defined"),
        [
            (["foo"], ["foo"]),
            ([None], ["foo"]),
            ([1], ["foo"]),
            ([None, "bar"], ["foo", "bar"]),
            ([None, 1], ["foo", "bar"]),
        ],
    )
    def test_compare_axis_names_passes(self, table_obj, loaded, defined):
        table_obj._compare_axis_names(loaded, defined, "foobar")

    @pytest.mark.parametrize(
        ("loaded", "defined"),
        [
            (["bar"], ["foo"]),
            ([None, "foo"], ["foo", "bar"]),
            (["bar", 1], ["foo", "bar"]),
        ],
    )
    def test_compare_axis_names_fails(self, table_obj, loaded, defined):
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            table_obj._compare_axis_names(loaded, defined, "foobar")
        assert check_error_or_warning(excinfo, "Trying to set names for foobar")


class TestDataTableInitOneLevel:
    @pytest.fixture(scope="class")
    @classmethod
    def multi_row_no_col_data(cls, generate_data_table_dict):
        df = pd.Series({"bar": 0, "baz": 1})
        return df, generate_data_table_dict(
            "multi_row_no_col_file.csv", df, rows="test_row", columns=None
        )

    @pytest.fixture(scope="class")
    @classmethod
    def multi_row_one_col_data(cls, generate_data_table_dict):
        df = pd.DataFrame({"foo": {"bar": 0, "baz": 1}})
        return df, generate_data_table_dict(
            "multi_row_one_col_file.csv", df, rows="test_row", columns="test_col"
        )

    @pytest.fixture(scope="class")
    @classmethod
    def one_row_multi_col_data(cls, generate_data_table_dict):
        df = pd.DataFrame({"foo": {"bar": 0}, "foobar": {"bar": 1}})
        return df, generate_data_table_dict(
            "one_row_multi_col_file.csv", df, rows="test_row", columns="test_col"
        )

    @pytest.fixture(scope="class")
    @classmethod
    def multi_row_multi_col_data(cls, generate_data_table_dict):
        df = pd.DataFrame(
            {"foo": {"bar": 0, "baz": 10}, "foobar": {"bar": 0, "baz": 20}}
        )
        return df, generate_data_table_dict(
            "multi_row_multi_col_file.csv", df, rows="test_row", columns="test_col"
        )

    def test_multi_row_no_col(self, multi_row_no_col_data):
        expected_df, table_dict = multi_row_no_col_data
        ds = data_tables.DataTable("ds_name", table_dict)
        test_param = ds.dataset["test_param"]
        assert not set(["test_row"]).symmetric_difference(test_param.dims)
        pd.testing.assert_series_equal(
            test_param.to_series(), expected_df, check_names=False
        )

    @pytest.mark.parametrize(
        "data_table_ref",
        [
            "multi_row_one_col_data",
            "one_row_multi_col_data",
            "multi_row_multi_col_data",
        ],
    )
    def test_multi_row_one_col(self, request, data_table_ref):
        expected_df, table_dict = request.getfixturevalue(data_table_ref)
        ds = data_tables.DataTable("ds_name", table_dict)
        test_param = ds.dataset["test_param"]
        assert not set(["test_row", "test_col"]).symmetric_difference(test_param.dims)
        pd.testing.assert_series_equal(
            test_param.to_series(), expected_df.stack(), check_names=False
        )

    @pytest.mark.parametrize(
        "data_table_ref",
        [
            "multi_row_one_col_data",
            "one_row_multi_col_data",
            "multi_row_multi_col_data",
        ],
    )
    def test_load_from_df(self, request, data_table_ref):
        expected_df, table_dict = request.getfixturevalue(data_table_ref)
        table_dict = table_dict.update({"table": data_table_ref})
        ds = data_tables.DataTable(
            "ds_name", table_dict, data_table_dfs={data_table_ref: expected_df}
        )
        test_param = ds.dataset["test_param"]
        assert not set(["test_row", "test_col"]).symmetric_difference(test_param.dims)
        pd.testing.assert_series_equal(
            test_param.to_series(), expected_df.stack(), check_names=False
        )

    def test_load_from_df_must_be_df(self, multi_row_no_col_data):
        expected_df, table_dict = multi_row_no_col_data
        table_dict = table_dict.update({"table": "foo"})
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            data_tables.DataTable(
                "ds_name", table_dict, data_table_dfs={"foo": expected_df}
            )
        assert check_error_or_warning(excinfo, "Data table must be a pandas DataFrame.")


class TestDataTableInitMultiLevel:
    @pytest.fixture(scope="class")
    @classmethod
    def multi_row_no_col_data(cls, generate_data_table_dict):
        df = pd.Series({("bar1", "bar2"): 0, ("baz1", "baz2"): 1})
        return df, generate_data_table_dict(
            "multi_row_no_col_file.csv",
            df,
            rows=["test_row1", "test_row2"],
            columns=None,
        )

    @pytest.fixture(scope="class")
    @classmethod
    def multi_row_one_col_data(cls, generate_data_table_dict):
        df = pd.DataFrame({"foo": {("bar1", "bar2"): 0, ("baz1", "baz2"): 1}})
        return df, generate_data_table_dict(
            "multi_row_one_col_file.csv",
            df,
            rows=["test_row1", "test_row2"],
            columns=["test_col"],
        )

    @pytest.fixture(scope="class")
    @classmethod
    def one_row_multi_col_data(cls, generate_data_table_dict):
        df = pd.DataFrame(
            {("foo1", "foo2"): {"bar": 0}, ("foobar1", "foobar2"): {"bar": 1}}
        )
        return df, generate_data_table_dict(
            "one_row_multi_col_file.csv",
            df,
            rows=["test_row"],
            columns=["test_col1", "test_col2"],
        )

    @pytest.fixture(scope="class")
    @classmethod
    def multi_row_multi_col_data(cls, generate_data_table_dict):
        df = pd.DataFrame(
            {
                ("foo1", "foo2"): {("bar1", "bar2"): 0, ("baz1", "baz2"): 10},
                ("foobar1", "foobar2"): {("bar1", "bar2"): 0, ("baz1", "baz2"): 20},
            }
        )
        return df, generate_data_table_dict(
            "multi_row_multi_col_file.csv",
            df,
            rows=["test_row1", "test_row2"],
            columns=["test_col1", "test_col2"],
        )

    def test_multi_row_no_col(self, multi_row_no_col_data):
        expected_df, table_dict = multi_row_no_col_data
        ds = data_tables.DataTable("ds_name", table_dict)
        test_param = ds.dataset["test_param"]
        assert not set(["test_row1", "test_row2"]).symmetric_difference(test_param.dims)
        pd.testing.assert_series_equal(
            test_param.to_series().dropna(),
            expected_df,
            check_names=False,
            check_dtype=False,
        )

    @pytest.mark.parametrize(
        "data_table_ref",
        [
            "multi_row_one_col_data",
            "one_row_multi_col_data",
            "multi_row_multi_col_data",
        ],
    )
    def test_multi_row_one_col(self, request, data_table_ref):
        expected_df, table_dict = request.getfixturevalue(data_table_ref)
        ds = data_tables.DataTable("ds_name", table_dict)
        test_param = ds.dataset["test_param"]
        all_dims = table_dict["rows"] + table_dict["columns"]
        assert not set(all_dims).symmetric_difference(test_param.dims)
        pd.testing.assert_frame_equal(
            test_param.to_series().dropna().unstack(table_dict["columns"]),
            expected_df,
            check_names=False,
            check_dtype=False,
        )


class TestDataTableSelectDropAdd:
    @pytest.fixture(scope="class")
    @classmethod
    def table_obj(cls):
        def _table_obj(**table_dict_kwargs):
            df = pd.DataFrame(
                {
                    "test_param": {
                        ("bar1", "baz1"): 0,
                        ("bar2", "baz2"): 1,
                        ("bar3", "baz3"): 2,
                        ("bar1", "baz4"): 3,
                    }
                }
            )
            table_dict = data_table_schema.CalliopeDataTable.model_validate(
                {
                    "table": "df",
                    "rows": ["test_row1", "test_row2"],
                    "columns": "inputs",
                    **table_dict_kwargs,
                }
            )
            ds = data_tables.DataTable("ds_name", table_dict, data_table_dfs={"df": df})
            return ds

        return _table_obj

    def test_select_keep_one(self, table_obj):
        data_table = table_obj(select={"test_row1": "bar1"})
        expected = pd.Series({("bar1", "baz1"): 0, ("bar1", "baz4"): 3})
        assert data_table.dataset.coords["test_row1"].item() == "bar1"
        pd.testing.assert_series_equal(
            data_table.dataset.test_param.to_series().dropna(),
            expected.sort_index(),
            check_dtype=False,
            check_names=False,
        )

    def test_select_keep_two(self, table_obj):
        data_table = table_obj(select={"test_row1": ["bar1", "bar2"]})
        expected = pd.Series(
            {("bar1", "baz1"): 0, ("bar2", "baz2"): 1, ("bar1", "baz4"): 3}
        )
        assert not set(["bar1", "bar2"]).symmetric_difference(
            data_table.dataset.coords["test_row1"].values
        )
        pd.testing.assert_series_equal(
            data_table.dataset.test_param.to_series().dropna(),
            expected.sort_index(),
            check_dtype=False,
            check_names=False,
        )

    def test_select_drop_one(self, table_obj):
        data_table = table_obj(
            select={"test_row1": "bar2", "test_row2": "baz2"},
            drop=["test_row1", "test_row2"],
        )
        assert not data_table.dataset.dims
        assert data_table.dataset.test_param.item() == 1

    def test_select_drop_two(self, table_obj):
        data_table = table_obj(select={"test_row1": "bar1"}, drop="test_row1")
        expected = pd.Series({"baz1": 0, "baz4": 3})
        assert "test_row1" not in data_table.dataset.dims
        pd.testing.assert_series_equal(
            data_table.dataset.test_param.to_series().dropna(),
            expected.sort_index(),
            check_dtype=False,
            check_names=False,
        )

    def test_drop_one(self, table_obj):
        data_table = table_obj(drop="test_row1")
        expected = pd.Series({"baz1": 0, "baz2": 1, "baz3": 2, "baz4": 3})
        assert "test_row1" not in data_table.dataset.dims
        pd.testing.assert_series_equal(
            data_table.dataset.test_param.to_series().dropna(),
            expected.sort_index(),
            check_dtype=False,
            check_names=False,
        )


class TestDataTableRenameDims:
    @pytest.fixture(scope="class")
    @classmethod
    def multi_row_one_col_data(cls, data_dir, dummy_int):
        """Fixture to create the xarray dataset from the data table, including dimension name mapping."""

        def _multi_row_one_col_data(
            mapping: dict, new_idx: list, new_cols: list
        ) -> xr.Dataset:
            df = pd.DataFrame(
                {"foo": {("bar1", "bar2"): 0, ("baz1", "baz2"): dummy_int}}
            )
            filepath = data_dir / "multi_row_one_col_file.csv"
            df.rename_axis(
                index=["test_row1", "test_row2"], columns=["test_col"]
            ).to_csv(filepath)
            table_dict = data_table_schema.CalliopeDataTable.model_validate(
                {
                    "table": filepath.as_posix(),
                    "rows": new_idx,
                    "columns": new_cols,
                    "add_dims": {"inputs": "test_param"},
                    "rename_dims": mapping,
                }
            )
            ds = data_tables.DataTable("ds_name", table_dict)
            return ds.dataset

        return _multi_row_one_col_data

    def test_fails_without_rename(self, dummy_int, multi_row_one_col_data):
        """Test that without dimension name mapping, the dataframe doesn't load successfully."""
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            multi_row_one_col_data({}, ["foobar", "test_row2"], ["test_col"])
        assert check_error_or_warning(
            excinfo,
            "Trying to set names for index but names in the file do no match names provided | "
            "in file: ['test_row1', 'test_row2'] | defined: ['foobar', 'test_row2'].",
        )

    @pytest.mark.parametrize(
        ("mapping", "idx", "col"),
        [
            ({"test_row1": "foobar"}, ["foobar", "test_row2"], ["test_col"]),
            (
                {"test_row1": "foobar", "test_col": "foobaz"},
                ["foobar", "test_row2"],
                ["foobaz"],
            ),
        ],
    )
    def test_rename(self, dummy_int, multi_row_one_col_data, mapping, idx, col):
        """Test that dimension name mapping propagates through from the initial dataframe to the final dataset."""
        dataset = multi_row_one_col_data(mapping, idx, col)
        assert not any(k in dataset.dims for k in mapping.keys())
        assert all(v in dataset.dims for v in mapping.values())
        assert (
            dataset["test_param"].sel(foobar="baz1", test_row2="baz2").item()
            == dummy_int
        )


class TestDataTableMalformed:
    @pytest.fixture(scope="class")
    @classmethod
    def table_obj(cls):
        def _table_obj(**table_dict_kwargs):
            df = pd.DataFrame(
                {
                    "foo": {
                        ("bar1", "baz1"): 0,
                        ("bar2", "baz2"): 1,
                        ("bar3", "baz3"): 2,
                        ("bar1", "baz4"): 3,
                    }
                }
            )
            table_dict = data_table_schema.CalliopeDataTable.model_validate(
                {"table": "df", "rows": ["test_row1", "test_row2"], **table_dict_kwargs}
            )
            ds = data_tables.DataTable("ds_name", table_dict, data_table_dfs={"df": df})
            return ds

        return _table_obj

    def test_check_processed_tdf_no_parameters_dim(self, table_obj):
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            table_obj()
        assert check_error_or_warning(excinfo, "The `inputs` dimension must exist")

    def test_check_processed_tdf_duplicated_idx(self, table_obj):
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            table_obj(drop="test_row2", add_dims={"inputs": "test_param"})
        assert check_error_or_warning(excinfo, "Duplicate index items found:")

    def test_check_processed_tdf_duplicated_dim_name(self, table_obj):
        with pytest.raises(
            ValidationError, match="Added dimensions must not be in columns or rows."
        ):
            table_obj(add_dims={"test_row2": "foo", "inputs": "test_param"})

    def test_too_many_called_cols(self, table_obj):
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            table_obj(columns=["foo", "bar"])
        assert check_error_or_warning(
            excinfo, "Expected 2 columns levels in loaded data."
        )

    def test_too_few_called_rows(self, table_obj):
        with pytest.raises(
            ValidationError, match="Either row or columns must be defined"
        ):
            table_obj(rows=None)

    def test_check_for_protected_params(self, table_obj):
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            table_obj(add_dims={"inputs": "template"})
        assert check_error_or_warning(
            excinfo,
            "Template calls (`template`) can only be used in the YAML model definition.",
        )


class TestDataTableLookupDictFromParam:
    @pytest.fixture(scope="class")
    @classmethod
    def table_obj(cls):
        df = pd.DataFrame(
            {
                "FOO": {("foo1", "bar1"): 1, ("foo1", "bar2"): 1},
                "BAR": {("foo1", "bar1"): 1, ("foo2", "bar2"): 1},
            }
        )
        table_dict = (
            calliope.schemas.data_table_schema.CalliopeDataTable.model_validate(
                {"table": "df", "rows": ["techs", "carriers"], "columns": "inputs"}
            )
        )
        ds = data_tables.DataTable("ds_name", table_dict, data_table_dfs={"df": df})
        return ds

    @pytest.mark.parametrize(
        ("param", "expected"),
        [
            ("FOO", CalliopeTechs(foo1={"FOO": ["bar1", "bar2"]})),
            ("BAR", CalliopeTechs(foo1={"BAR": "bar1"}, foo2={"BAR": "bar2"})),
        ],
    )
    def test_carrier_info_dict_from_model_data_var(self, table_obj, param, expected):
        carrier_info = table_obj.lookup_def_from_param(param, "carriers")
        assert carrier_info == expected

    def test_carrier_info_dict_from_model_data_var_missing_dim(self, table_obj):
        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            table_obj.lookup_def_from_param("FOO", "foobar")
        assert check_error_or_warning(
            excinfo,
            "Loading FOO with missing dimension(s). Must contain `techs` and `foobar`, received: ('techs', 'carriers')",
        )


class TestDataTableTechDict:
    @pytest.fixture(scope="class")
    @classmethod
    def table_obj(cls):
        def _table_obj(df_dict, rows="techs"):
            df = pd.DataFrame(df_dict)
            table_dict = (
                calliope.schemas.data_table_schema.CalliopeDataTable.model_validate(
                    {"table": "df", "rows": rows, "columns": "inputs"}
                )
            )
            ds = data_tables.DataTable("ds_name", table_dict, data_table_dfs={"df": df})
            return ds

        return _table_obj

    def test_tech_dict_from_one_param(self, table_obj):
        df_dict = {"test_param": {"foo1": 1, "foo2": 2}}
        tech_dict, base_dict = table_obj(df_dict).tech_def()

        assert tech_dict == CalliopeTechs(foo1={}, foo2={})
        assert base_dict == CalliopeTechs()

    def test_tech_dict_from_two_param(self, table_obj):
        df_dict = {"foo": {"foo1": 1, "foo2": 2}, "bar": {"bar1": 1, "bar2": 2}}
        tech_dict, base_dict = table_obj(df_dict).tech_def()

        assert tech_dict == CalliopeTechs(foo1={}, foo2={}, bar1={}, bar2={})
        assert base_dict == CalliopeTechs()

    def test_tech_dict_from_parent(self, table_obj):
        df_dict = {"base_tech": {"foo1": "transmission", "foo2": "supply"}}
        tech_dict, base_dict = table_obj(df_dict).tech_def()

        assert tech_dict == CalliopeTechs(foo1={}, foo2={})
        assert base_dict == CalliopeTechs(
            foo1={"base_tech": "transmission"}, foo2={"base_tech": "supply"}
        )

    def test_tech_dict_from_parent_and_param(self, table_obj):
        df_dict = {"base_tech": {"foo1": "transmission"}, "other_param": {"bar1": 1}}
        tech_dict, base_dict = table_obj(df_dict).tech_def()

        assert tech_dict == CalliopeTechs(foo1={}, bar1={})
        assert base_dict == CalliopeTechs(foo1={"base_tech": "transmission"})

    def test_tech_dict_from_to_from(self, table_obj):
        df_dict = {
            "link_from": {"foo1": "bar1", "foo2": "bar2"},
            "link_to": {"foo1": "bar2", "foo3": "bar1"},
        }
        tech_dict, base_dict = table_obj(df_dict).tech_def()

        assert tech_dict == CalliopeTechs(foo1={}, foo2={}, foo3={})
        assert base_dict == CalliopeTechs(
            foo1={"link_from": "bar1", "link_to": "bar2"},
            foo2={"link_from": "bar2"},
            foo3={"link_to": "bar1"},
        )

    def test_tech_dict_active(self, table_obj):
        df_dict = {"active": {"foo1": True, "foo2": False}}
        tech_dict, base_dict = table_obj(df_dict).tech_def()

        assert tech_dict == CalliopeTechs(foo1={}, foo2={})
        assert base_dict == CalliopeTechs(foo1={"active": True}, foo2={"active": False})

    def test_tech_dict_empty(self, table_obj):
        df_dict = {"available_area": {"foo1": 1}}
        tech_dict, base_dict = table_obj(df_dict, rows="nodes").tech_def()

        assert not tech_dict.root
        assert not base_dict.root


class TestDataTableNodeDict:
    @pytest.fixture(scope="class")
    @classmethod
    def table_obj(cls):
        def _table_obj(df_dict, rows=["nodes", "techs"]):
            df = pd.DataFrame(df_dict)
            table_dict = data_table_schema.CalliopeDataTable.model_validate(
                {"table": "df", "rows": rows, "columns": "inputs"}
            )
            ds = data_tables.DataTable("ds_name", table_dict, data_table_dfs={"df": df})
            return ds

        return _table_obj

    def test_node_dict_from_one_param(self, table_obj):
        df_dict = {"available_area": {("foo1", "bar1"): 1, ("foo2", "bar2"): 2}}
        tech_dict = CalliopeTechs(bar1={}, bar2={})
        node_dict = table_obj(df_dict).node_def(tech_dict)

        assert node_dict == CalliopeNodes(
            foo1={"techs": {"bar1": {}}}, foo2={"techs": {"bar2": {}}}
        )

    def test_node_dict_from_two_param(self, table_obj):
        df_dict = {
            "available_area": {("foo1", "bar1"): 1, ("foo1", "bar2"): 2},
            "other_param": {("foo2", "bar2"): 1},
        }
        tech_dict = CalliopeTechs(bar1={}, bar2={})
        node_dict = table_obj(df_dict).node_def(tech_dict)

        assert node_dict == CalliopeNodes(
            foo1={"techs": {"bar1": {}, "bar2": {}}}, foo2={"techs": {"bar2": {}}}
        )

    def test_node_dict_extra_dim_in_param(self, table_obj):
        df_dict = {
            "available_area": {("foo1", "bar1", "baz1"): 1, ("foo2", "bar2", "baz2"): 2}
        }
        tech_dict = CalliopeTechs(bar1={}, bar2={})
        node_dict = table_obj(df_dict, rows=["nodes", "techs", "carriers"]).node_def(
            tech_dict
        )

        assert node_dict == CalliopeNodes(
            foo1={"techs": {"bar1": {}}}, foo2={"techs": {"bar2": {}}}
        )

    def test_node_dict_node_not_in_ds(self, table_obj):
        node_tech_df_dict = {"my_param": {("foo1", "bar1"): 1, ("foo1", "bar2"): 2}}
        node_df_dict = {"available_area": {"foo2": 1}}
        tech_dict = CalliopeTechs(bar1={}, bar2={})
        node_tech_ds = table_obj(node_tech_df_dict)
        node_ds = table_obj(node_df_dict, rows="nodes")
        node_tech_ds.dataset = node_tech_ds.dataset.merge(node_ds.dataset, join="outer")

        node_dict = node_tech_ds.node_def(tech_dict)
        assert node_dict == CalliopeNodes(
            foo1={"techs": {"bar1": {}, "bar2": {}}}, foo2={"techs": {}}
        )

    def test_node_dict_active_node_tech(self, table_obj):
        """`active` defined over nodes and techs is passed through to the node definition."""
        df_dict = {"active": {("foo1", "bar1"): False, ("foo2", "bar1"): True}}
        tech_dict = CalliopeTechs(bar1={}, bar2={})
        node_dict = table_obj(df_dict, rows=["nodes", "techs"]).node_def(tech_dict)

        assert node_dict == CalliopeNodes(
            foo1={"techs": {"bar1": {"active": False}}},
            foo2={"techs": {"bar1": {"active": True}}},
        )

    def test_node_dict_active_node_tech_extra_inputs(self, table_obj):
        """`active` defined over nodes and techs is passed through to the node definition."""
        df_dict = {
            "active": {("foo1", "bar1"): False, ("foo2", "bar1"): True},
            "available_area": {("foo1", "bar2"): 1},
        }
        tech_dict = CalliopeTechs(bar1={}, bar2={})
        node_dict = table_obj(df_dict, rows=["nodes", "techs"]).node_def(tech_dict)

        assert node_dict == CalliopeNodes(
            foo1={"techs": {"bar1": {"active": False}, "bar2": {}}},
            foo2={"techs": {"bar1": {"active": True}}},
        )

    def test_node_dict_active_tech_node(self, table_obj):
        """`active` defined over nodes and techs is passed through to the node definition."""
        df_dict = {"active": {("bar1", "foo1"): False, ("bar1", "foo2"): True}}
        tech_dict = CalliopeTechs(bar1={}, bar2={})
        node_dict = table_obj(df_dict, rows=["techs", "nodes"]).node_def(tech_dict)

        assert node_dict == CalliopeNodes(
            foo1={"techs": {"bar1": {"active": False}}},
            foo2={"techs": {"bar1": {"active": True}}},
        )

    def test_node_dict_no_info(self, table_obj):
        df_dict = {"param": {"foo1": 1, "foo2": 2}}
        tech_dict = CalliopeTechs(bar1={"base_tech": "transmission"}, bar2={})
        node_dict = table_obj(df_dict, rows="techs").node_def(tech_dict)

        assert node_dict == CalliopeNodes()

    def test_node_dict_nodes_only_table(self, table_obj):
        """A data table indexed only over `nodes` registers those nodes without requiring local techs."""
        df_dict = {
            "latitude": {"foo1": 52.0, "foo2": 52.1},
            "longitude": {"foo1": 4.3, "foo2": 4.4},
        }
        tech_dict = CalliopeTechs(bar1={"base_tech": "transmission"}, bar2={})
        node_dict = table_obj(df_dict, rows="nodes").node_def(tech_dict)

        assert node_dict == CalliopeNodes(foo1={"techs": {}}, foo2={"techs": {}})

    def test_node_dict_active_node_only(self, table_obj):
        """`active` defined over `nodes` is passed through to the node definition."""
        df_dict = {"active": {"foo1": False, "foo2": True}}
        tech_dict = CalliopeTechs(bar1={})
        node_dict = table_obj(df_dict, rows="nodes").node_def(tech_dict)

        assert node_dict == CalliopeNodes(
            foo1={"active": False, "techs": {}}, foo2={"active": True, "techs": {}}
        )

    def test_node_dict_skips_inactive_tech(self, table_obj):
        """Techs in the data table but missing from techs_incl_inheritance because of active=False should be skipped."""
        df_dict = {"available_area": {("foo1", "bar1"): 1, ("foo1", "bar2"): 2}}
        tech_dict = CalliopeTechs(bar1={})  # bar2 is inactive / filtered out
        node_dict = table_obj(df_dict).node_def(tech_dict)

        assert node_dict == CalliopeNodes(foo1={"techs": {"bar1": {}}})

    def test_transmission_tech_with_nodes(self, table_obj):
        df_dict = {"param": {("foo1", "bar1"): 1, ("foo2", "bar2"): 2}}
        tech_dict = CalliopeTechs(bar1={"base_tech": "transmission"}, bar2={})

        with pytest.raises(calliope.exceptions.ModelError) as excinfo:
            table_obj(df_dict).node_def(tech_dict)

        assert check_error_or_warning(
            excinfo,
            "Cannot define transmission technology data over the `nodes` dimension",
        )
