import numpy as np
import pandas as pd
import pytest
import xarray as xr

from calliope import exceptions
from calliope.backend import eval_attrs, helper_functions

from ..common.util import check_error_or_warning


@pytest.fixture(scope="module")
def expression():
    return helper_functions.helpers_for("expression")


@pytest.fixture(scope="module")
def where():
    return helper_functions.helpers_for("where")


@pytest.fixture(scope="class")
def where_any(where, parsing_kwargs):
    return where["any"](**parsing_kwargs)


@pytest.fixture(scope="class")
def expression_sum(expression, parsing_kwargs):
    return expression["sum"](**parsing_kwargs)


@pytest.fixture(scope="class")
def expression_reduce_carrier_dim(expression, parsing_kwargs):
    return expression["reduce_carrier_dim"](**parsing_kwargs)


@pytest.fixture(scope="class")
def expression_select_from_lookup_arrays(expression, parsing_kwargs):
    return expression["select_from_lookup_arrays"](**parsing_kwargs)


@pytest.fixture(scope="class")
def expression_get_val_at_index(expression, parsing_kwargs):
    return expression["get_val_at_index"](**parsing_kwargs)


@pytest.fixture(scope="class")
def expression_roll(expression, parsing_kwargs):
    return expression["roll"](**parsing_kwargs)


@pytest.fixture(scope="class")
def expression_where(expression, parsing_kwargs):
    return expression["where"](**parsing_kwargs)


@pytest.fixture(scope="class")
def expression_group_sum(expression, parsing_kwargs):
    func = expression["group_sum"](**parsing_kwargs)
    func._attrs.math = func._attrs.math.update(
        {"dimensions": {"new_dim": {"iterator": "nd", "dtype": "string"}}}
    )
    return func


@pytest.fixture(scope="class")
def expression_group_datetime(expression, parsing_kwargs):
    func = expression["group_datetime"](**parsing_kwargs)
    func._attrs.math = func._attrs.math.update(
        {
            "dimensions": {
                "date": {"iterator": "d", "dtype": "string"},
                "time": {"iterator": "t", "dtype": "string"},
                "hour": {"iterator": "h", "dtype": "integer"},
            }
        }
    )
    return func


@pytest.fixture(scope="class")
def expression_sum_next_n(expression, parsing_kwargs):
    return expression["sum_next_n"](**parsing_kwargs)


@pytest.fixture(scope="class")
def expression_map_dim(expression, parsing_kwargs):
    return expression["map_dim"](**parsing_kwargs)


@pytest.fixture(scope="class")
def where_map_dim(where, parsing_kwargs):
    return where["map_dim"](**parsing_kwargs)


class TestAsArray:
    @pytest.fixture(scope="class")
    @classmethod
    def parsing_kwargs(cls, dummy_model_data, dummy_model_math):
        attrs = eval_attrs.EvalAttrs(
            input_data=dummy_model_data, equation_name="foo", math=dummy_model_math
        )
        return {"return_type": "array", "attrs": attrs}

    @pytest.mark.parametrize(
        ("string_type", "func_name"), [("where", "any"), ("expression", "sum")]
    )
    def test_duplicate_name_exception(self, string_type, func_name):
        with pytest.raises(ValueError, match=rf".*{string_type}.*{func_name}.*"):

            class MyNewFunc(helper_functions.ParsingHelperFunction):
                NAME = func_name
                ALLOWED_IN = [string_type]

                def __call__(self):
                    return None

    @pytest.mark.parametrize(
        ("string_types", "func_name"),
        [
            (["where"], "select_from_lookup_arrays"),
            (["expression", "where"], "my_new_func"),
        ],
    )
    def test_new_func(self, string_types, func_name):
        class MyNewFunc(helper_functions.ParsingHelperFunction):
            NAME = func_name
            ALLOWED_IN = string_types

            def __call__(self):
                return None

        assert all(func_name in helper_functions.helpers_for(i) for i in string_types)

    @pytest.mark.parametrize(
        ("attrs", "missing"),
        [
            ({}, "NAME, ALLOWED_IN"),
            ({"NAME": "missing_allowed_in"}, "ALLOWED_IN"),
            ({"ALLOWED_IN": ["where"]}, "NAME"),
        ],
    )
    def test_missing_required_class_attrs(self, attrs, missing):
        with pytest.raises(
            TypeError, match=rf"must define class attribute\(s\): {missing}"
        ):
            type("IncompleteFunc", (helper_functions.ParsingHelperFunction,), attrs)

    @pytest.mark.parametrize("arr", ["with_inf", "no_dims", "timesteps"])
    def test_any_not_bool(self, dummy_model_data: xr.Dataset, where_any, arr):
        with pytest.raises(
            exceptions.BackendError, match="Input to `any` must be a boolean array"
        ):
            where_any(dummy_model_data[arr], over="techs")

    @pytest.mark.parametrize(
        ("var", "over", "expected"),
        [
            ("with_inf_as_bool", "techs", "nodes_true"),
            ("all_false", "techs", "nodes_false"),
        ],
    )
    def test_any_exists(self, where_any, dummy_model_data, var, over, expected):
        summed = where_any(dummy_model_data[var], over=over)
        assert summed.equals(dummy_model_data[expected])

    @pytest.mark.parametrize("over", ["techs", ["techs"]])
    def test_sum_one_dim(self, expression_sum, dummy_model_data, over):
        summed_array = expression_sum(dummy_model_data.only_techs, over=over)
        assert not summed_array.shape
        assert summed_array == 6

    @pytest.mark.parametrize("over", ["techs", ["techs"]])
    def test_sum_one_of_two_dims(self, expression_sum, dummy_model_data, over):
        summed_array = expression_sum(dummy_model_data.with_inf, over=over)
        assert summed_array.shape == (2,)
        assert np.array_equal(summed_array, [5, np.inf])

    def test_expression_sum_two_dims(self, expression_sum, dummy_model_data):
        summed_array = expression_sum(
            dummy_model_data.with_inf_as_bool, over=["nodes", "techs"]
        )
        assert not summed_array.shape
        assert summed_array == 5

    def test_reduce_carrier_dim(self, expression_reduce_carrier_dim, dummy_model_data):
        reduced = expression_reduce_carrier_dim(
            dummy_model_data.all_true_carriers, "out"
        )

        assert dummy_model_data.carrier_out.sum() == reduced.sum()
        assert not set(reduced.dims).symmetric_difference(["nodes", "techs"])

    @pytest.mark.parametrize(
        ("lookup", "expected"),
        [
            (
                {"techs": "lookup_techs"},
                [[1.0, np.nan, np.nan, np.nan], [np.inf, np.nan, 2.0, np.nan]],
            ),
            (
                {"nodes": "lookup_multi_dim_nodes", "techs": "lookup_multi_dim_techs"},
                [[np.inf, np.nan, 2, np.nan], [3, np.nan, np.nan, np.nan]],
            ),
        ],
    )
    def test_select_from_lookup_arrays(
        self, expression_select_from_lookup_arrays, dummy_model_data, lookup, expected
    ):
        new_array = expression_select_from_lookup_arrays(
            dummy_model_data.with_inf,
            **{k: dummy_model_data[v] for k, v in lookup.items()},
        )
        assert np.array_equal(
            new_array.transpose(*dummy_model_data.with_inf.dims),
            expected,
            equal_nan=True,
        )
        for dim in dummy_model_data.with_inf.dims:
            assert new_array[dim].equals(dummy_model_data[dim])

    def test_select_from_lookup_arrays_fail_dim_not_in_component(
        self, expression_select_from_lookup_arrays, dummy_model_data
    ):
        with pytest.raises(exceptions.BackendError) as excinfo:
            expression_select_from_lookup_arrays(
                dummy_model_data.nodes_true, techs=dummy_model_data.lookup_techs
            )
        assert check_error_or_warning(
            excinfo,
            "Cannot select items from `nodes_true` on the dimensions {'techs'} since "
            "the array is not indexed over the dimensions {'techs'}",
        )

    def test_select_from_lookup_arrays_fail_dim_slicer_mismatch(
        self, expression_select_from_lookup_arrays, dummy_model_data
    ):
        with pytest.raises(exceptions.BackendError) as excinfo:
            expression_select_from_lookup_arrays(
                dummy_model_data.with_inf,
                techs=dummy_model_data.lookup_techs,
                nodes=dummy_model_data.lookup_multi_dim_nodes,
            )
        assert check_error_or_warning(
            excinfo,
            ["lookup arrays used to select items from `with_inf", "'techs'", "'nodes'"],
        )

    def test_select_from_lookup_arrays_no_match(
        self, expression_select_from_lookup_arrays, dummy_model_data
    ):
        with pytest.raises(IndexError) as excinfo:
            expression_select_from_lookup_arrays(
                dummy_model_data.with_inf, techs=dummy_model_data.lookup_techs_no_match
            )
        assert check_error_or_warning(
            excinfo,
            "Trying to select items on the dimension techs from the lookup_techs_no_match lookup array, but no matches found.",
        )

    @pytest.mark.parametrize(
        ("idx", "expected"),
        [(0, "2000-01-01 00:00"), (1, "2000-01-01 01:00"), (-1, "2000-01-01 03:00")],
    )
    def test_get_val_at_index(self, expression_get_val_at_index, idx, expected):
        assert expression_get_val_at_index(timesteps=idx) == pd.to_datetime(expected)

    @pytest.mark.parametrize("mapping", [{}, {"foo": 1, "bar": 1}])
    def test_get_val_at_index_not_one_mapping(
        self, expression_get_val_at_index, mapping
    ):
        with pytest.raises(ValueError) as excinfo:  # noqa: PT011, false positive.
            expression_get_val_at_index(**mapping)
        assert check_error_or_warning(
            excinfo, "Supply one (and only one) dimension:index mapping"
        )

    @pytest.mark.parametrize(("to_roll", "expected"), [(1, 3), (1.0, 3), (-3.0, 3)])
    def test_roll(self, expression_roll, dummy_model_data, to_roll, expected):
        rolled = expression_roll(dummy_model_data.with_inf, techs=to_roll)
        assert rolled.sel(nodes="foo", techs="foobar") == expected

    def test_expression_where_techs_only(self, expression_where, dummy_model_data):
        """Test that applying where array masks expected values without affecting the array dimensions."""
        where_array = xr.DataArray(
            [True, True, False, False], coords={"techs": dummy_model_data.techs}
        )
        result = expression_where(dummy_model_data.only_techs, where_array)
        np.testing.assert_equal(result.values, [np.nan, 1, np.nan, np.nan])

    def test_expression_where_techs_add_nodes(self, expression_where, dummy_model_data):
        """Test that applying where array masks expected values _and_ adds to the new array dimensions with a known dim."""
        where_array = xr.DataArray(
            [[True, True, False, False], [False, False, True, True]],
            coords={"nodes": dummy_model_data.nodes, "techs": dummy_model_data.techs},
        )
        result = expression_where(dummy_model_data.only_techs, where_array)
        assert result.nodes.equals(dummy_model_data.nodes)

        expected = xr.DataArray(
            [[np.nan, 1, np.nan, np.nan], [np.nan, np.nan, 2, 3]],
            coords={"nodes": dummy_model_data.nodes, "techs": dummy_model_data.techs},
        )
        assert result.equals(expected.transpose(*result.dims))

    def test_expression_where_techs_add_new_dim(
        self, expression_where, dummy_model_data
    ):
        """Test that applying where array masks expected values _and_ adds to the new array dimensions with a new dim."""
        where_array = xr.DataArray(
            [[True, True, False, False], [False, False, True, True]],
            coords={"new_dim": ["a", "b"], "techs": dummy_model_data.techs},
        )
        result = expression_where(dummy_model_data.only_techs, where_array)
        assert "new_dim" not in dummy_model_data.coords
        expected = xr.DataArray(
            [[np.nan, 1, np.nan, np.nan], [np.nan, np.nan, 2, 3]],
            coords={"new_dim": ["a", "b"], "techs": dummy_model_data.techs},
        )
        assert result.equals(expected.transpose(*result.dims))

    def test_expression_where_no_shared_dim(self, expression_where, dummy_model_data):
        """Test that applying where array with no shared dims combines dims in new array."""
        where_array = xr.DataArray([True, False], coords={"new_dim": ["a", "b"]})
        result = expression_where(dummy_model_data.only_techs, where_array)

        expected = xr.DataArray(
            [[np.nan, 1, 2, 3], [np.nan, np.nan, np.nan, np.nan]],
            coords={"new_dim": ["a", "b"], "techs": dummy_model_data.techs},
        )
        assert result.equals(expected.transpose(*result.dims))

    def test_expression_where_no_initial_dim(self, expression_where, dummy_model_data):
        """Test that applying where array adds a dim where there wasn't one before."""
        where_array = xr.DataArray(
            [True, False], coords={"nodes": dummy_model_data.nodes}
        )
        result = expression_where(dummy_model_data.no_dims, where_array)

        expected = xr.DataArray([2, np.nan], coords={"nodes": dummy_model_data.nodes})
        assert result.equals(expected.transpose(*result.dims))

    @pytest.mark.parametrize(
        ("groupings", "expected"),
        [
            (["group_1", np.nan, "group_1", "group_2"], [[2, 3], [np.inf, np.nan]]),
            (["group_1", "group_1", "group_2", "group_2"], [[1, 4], [np.inf, 1]]),
        ],
    )
    def test_expression_group_sum_one_dim(
        self, expression_group_sum, dummy_model_data, groupings, expected
    ):
        groupby = xr.DataArray(
            groupings, coords={"techs": dummy_model_data.with_inf.techs}
        ).where(lambda x: x != "nan")
        expected_da = xr.DataArray(
            expected,
            coords={
                "nodes": dummy_model_data.with_inf.nodes,
                "new_dim": pd.Index(["group_1", "group_2"]),
            },
        )
        result = expression_group_sum(
            dummy_model_data.with_inf, groupby, expected_da.new_dim
        )
        assert result.equals(expected_da.broadcast_like(result))

    def test_expression_group_sum_multi_dim(
        self, expression_group_sum, dummy_model_data
    ):
        groupings = [
            ["group_1", np.nan, "group_1", "group_2"],
            [np.nan, "group_1", "group_1", "group_2"],
        ]
        groupby = xr.DataArray(
            groupings, coords=dummy_model_data.with_inf.coords
        ).where(lambda x: x != "nan")
        expected_da = xr.DataArray([5, 3], coords={"new_dim": ["group_1", "group_2"]})
        result = expression_group_sum(
            dummy_model_data.with_inf, groupby, expected_da.new_dim
        )
        assert result.equals(expected_da)

    def test_expression_group_sum_fail_no_members(
        self, expression_group_sum, dummy_model_data
    ):
        """A grouping with no members is an error."""
        groupby = xr.DataArray(
            [np.nan, np.nan, np.nan, np.nan],
            coords={"techs": dummy_model_data.with_inf.techs},
            name="no_groups",
        )
        with pytest.raises(exceptions.BackendError) as excinfo:
            expression_group_sum(
                dummy_model_data.with_inf,
                groupby,
                xr.DataArray(["group_1"], name="new_dim"),
            )
        assert check_error_or_warning(excinfo, "`no_groups` has no values.")

    def test_expression_group_datetime_date(
        self, expression_group_datetime, dummy_model_data
    ):
        expected = xr.DataArray([4], coords={"date": ["2000-01-01"]})
        result = expression_group_datetime(
            dummy_model_data.timeseries_data, dummy_model_data.timesteps, expected.date
        )
        assert result.equals(expected)

    def test_expression_group_datetime_time(
        self, expression_group_datetime, dummy_model_data
    ):
        expected = xr.DataArray(
            [1, 1, 1, 1],
            coords={"time": ["00:00:00", "01:00:00", "02:00:00", "03:00:00"]},
        )
        result = expression_group_datetime(
            dummy_model_data.timeseries_data, dummy_model_data.timesteps, expected.time
        )
        assert result.equals(expected)

    def test_expression_group_datetime_hour(
        self, expression_group_datetime, dummy_model_data
    ):
        expected = xr.DataArray([1, 1, 1, 1], coords={"hour": [0, 1, 2, 3]})
        result = expression_group_datetime(
            dummy_model_data.timeseries_data, dummy_model_data.timesteps, expected.hour
        )
        assert result.equals(expected)

    def test_expression_group_datetime_multidim(
        self, expression_group_datetime, dummy_model_data
    ):
        expected = xr.DataArray(
            np.ones((2, 4)),
            coords={"nodes": dummy_model_data.nodes, "hour": [0, 1, 2, 3]},
        )
        result = expression_group_datetime(
            dummy_model_data.timeseries_nodes_data,
            dummy_model_data.timesteps,
            expected.hour,
        )
        assert result.equals(expected.transpose(*result.dims))

    def test_expression_sum_next_n_onedim(
        self, expression_sum_next_n, dummy_model_data
    ):
        expected = xr.DataArray([1, 3, 5, 3], coords=dummy_model_data.only_techs.coords)
        result = expression_sum_next_n(
            dummy_model_data.only_techs, dummy_model_data.techs, 2
        )
        assert result.equals(expected)

    def test_expression_sum_next_n_multidim(
        self, expression_sum_next_n, dummy_model_data
    ):
        expected = xr.DataArray(
            [[1.0, 1.0, 4.0, 3.0], [np.inf, 3, 1, np.nan]],
            coords=dummy_model_data.with_inf.coords,
        )
        result = expression_sum_next_n(
            dummy_model_data.with_inf, dummy_model_data.techs, 2
        )
        assert result.equals(expected.transpose(*result.dims))

    @pytest.mark.parametrize("fixture", ["where_map_dim", "expression_map_dim"])
    def test_map_dim(self, request, fixture, dummy_model_data):
        map_dim = request.getfixturevalue(fixture)
        mapper = xr.DataArray(
            ["foo", np.nan, "bar", "foo"], coords={"techs": dummy_model_data.techs}
        )
        expected = xr.DataArray(
            [[True, False, False, True], [False, False, True, False]],
            coords={"nodes": dummy_model_data.nodes, "techs": dummy_model_data.techs},
        )
        result = map_dim(dummy_model_data.nodes, mapper)
        assert result.equals(expected.transpose(*result.dims))


class TestAsMathString:
    @pytest.fixture(scope="class")
    @classmethod
    def parsing_kwargs(cls, dummy_model_data, dummy_model_math):
        attrs = eval_attrs.EvalAttrs(
            input_data=dummy_model_data, equation_name="foo", math=dummy_model_math
        )
        return {"return_type": "math_string", "attrs": attrs}

    def test_any_not_exists(self, where_any):
        summed_string = where_any("foo", over="techs")
        assert (
            summed_string
            == r"\bigvee\limits_{\substack{\text{tech} \in \text{techs}}} (foo)"
        )

    @pytest.mark.parametrize(
        ("over", "expected_substring"),
        [
            ("techs", r"\substack{\text{tech} \in \text{techs}}"),
            (["techs"], r"\substack{\text{tech} \in \text{techs}}"),
            (
                ["nodes", "techs"],
                r"\substack{\text{node} \in \text{nodes} \\ \text{tech} \in \text{techs}}",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("func_string", "latex_func"),
        [("where_any", r"\bigvee"), ("expression_sum", r"\sum")],
    )
    def test_sum(self, request, over, expected_substring, func_string, latex_func):
        func = request.getfixturevalue(func_string)
        summed_string = func(r"\textit{with_inf}_\text{node,tech}", over=over)
        assert (
            summed_string
            == rf"{latex_func}\limits_{{{expected_substring}}} (\textit{{with_inf}}_\text{{node,tech}})"
        )

    def test_squeeze_carriers(self, expression_reduce_carrier_dim):
        reduced_string = expression_reduce_carrier_dim("foo", "out")
        assert (
            reduced_string
            == r"\sum\limits_{\text{carrier} \in \text{carrier_out}} (foo)"
        )

    def test_select_from_lookup_arrays(self, expression_select_from_lookup_arrays):
        select_from_lookup_arrays_string = expression_select_from_lookup_arrays(
            r"\textit{node}_\text{node,tech}",
            nodes="new_nodes",
            techs=r"\textit{new_techs}_{node,tech}",
        )
        assert (
            select_from_lookup_arrays_string
            == r"\textit{node}_\text{node=new_nodes[node],tech=\textit{new_techs}_{node,tech}[tech]}"
        )

    def test_get_val_at_index(self, expression_get_val_at_index):
        outstring = expression_get_val_at_index(timesteps="1")
        assert outstring == "timesteps[1]"

    @pytest.mark.parametrize(
        ("instring", "expected_substring"),
        [
            (r"\textit{foo}_\text{tech}", r"tech+1"),
            (r"\textit{foo}_\text{bar}", r"bar"),
            (r"\textit{foo}_\text{tech,bar}", r"tech+1,bar"),
            (r"\textit{foo}_\text{foobar,bar_foo,tech}", r"foobar,bar_foo,tech+1"),
            (r"\textit{foo}_\text{foo=bar,tech}", r"foo=bar,tech+1"),
            (r"\textit{foo}_\text{baz,tech,bar,tech}", r"baz,tech+1,bar,tech+1"),
        ],
    )
    def test_roll(self, expression_roll, instring, expected_substring):
        rolled_string = expression_roll(instring, techs="-1")
        assert rolled_string == rf"\textit{{foo}}_\text{{{expected_substring}}}"

    def test_expression_where_no_dims(self, expression_where):
        expression_where_string = expression_where(r"\text{foo}", r"\text{bar}")
        assert expression_where_string == r"(\text{foo} \text{ if } (\text{bar}))"

    def test_expression_where_with_dims(self, expression_where):
        expression_where_string = expression_where(
            r"\textbf{foo}_\text{techs}", r"\textit{bar}_\text{nodes}"
        )
        assert (
            expression_where_string
            == r"(\textbf{foo}_\text{techs} \text{ if } (\textit{bar}_\text{nodes}))"
        )

    def test_expression_group_sum_onedim(self, expression_group_sum):
        expression_group_sum_string = expression_group_sum(
            r"\textbf{foo}_\text{tech,node,carrier}",
            r"\textit{bar}_\text{tech}",
            "new_dim",
        )
        assert (
            expression_group_sum_string
            == r"\sum\limits_{\substack{\text{tech} \in \text{techs} \\ \text{ if } \textit{bar}_\text{tech} = \text{nd}}} (\textbf{foo}_\text{tech,node,carrier})"
        )

    def test_expression_group_sum_multidim(self, expression_group_sum):
        expression_group_sum_string = expression_group_sum(
            r"\textbf{foo}_\text{tech,node,carrier}",
            r"\textit{bar}_\text{tech,node}",
            "new_dim",
        )
        assert (
            expression_group_sum_string
            == r"\sum\limits_{\substack{\text{tech} \in \text{techs} \\ \text{node} \in \text{nodes} \\ \text{ if } \textit{bar}_\text{tech,node} = \text{nd}}} (\textbf{foo}_\text{tech,node,carrier})"
        )

    def test_expression_group_datetime_hour(self, expression_group_datetime):
        expression_group_datetime_string = expression_group_datetime(
            r"\textbf{foo}_\text{timestep}", "timesteps", "date"
        )
        assert (
            expression_group_datetime_string
            == r"\sum\limits_{\substack{\text{timestep} \in \text{timesteps} \text{ if } \text{date}(\text{timestep}) = \text{d}}} (\textbf{foo}_\text{timestep})"
        )

    def test_expression_group_datetime_multidim(self, expression_group_datetime):
        expression_group_datetime_string = expression_group_datetime(
            r"\textbf{foo}_\text{timestep,node}", "timesteps", "date"
        )
        assert (
            expression_group_datetime_string
            == r"\sum\limits_{\substack{\text{timestep} \in \text{timesteps} \text{ if } \text{date}(\text{timestep}) = \text{d}}} (\textbf{foo}_\text{timestep,node})"
        )

    def test_expression_sum_next_n_onedim(self, expression_sum_next_n):
        expression_sum_next_n_string = expression_sum_next_n(
            r"\textbf{foo}_\text{timestep}", "timesteps", 4
        )
        assert (
            expression_sum_next_n_string
            == r"\sum\limits_{\text{t}=\text{timestep}}^{\text{timestep}+4} (\textbf{foo}_\text{t})"
        )

    def test_expression_sum_next_n_multidim(self, expression_sum_next_n):
        expression_sum_next_n_string = expression_sum_next_n(
            r"\textbf{foo}_\text{timestep,node}", "timesteps", 4
        )
        assert (
            expression_sum_next_n_string
            == r"\sum\limits_{\text{t}=\text{timestep}}^{\text{timestep}+4} (\textbf{foo}_\text{t,node})"
        )

    @pytest.mark.parametrize("fixture", ["where_map_dim", "expression_map_dim"])
    def test_map_dim(self, request, fixture):
        map_dim = request.getfixturevalue(fixture)
        map_dim_string = map_dim(r"\text{foo}", r"\textit{bar}_\text{techs}")
        assert map_dim_string == r"[\text{foo} = \textit{bar}_\text{techs}]"


def _over(data: xr.Dataset, dim: str, values: list) -> xr.DataArray:
    """A 1-D array over `dim`, with `dim`'s coordinates from `data`."""
    return xr.DataArray(values, coords={dim: data[dim]})


class TestInnerWhere:
    """Arithmetic inside a helper is only calculated where the helper's result needs it.

    E.g.:
    - if a sum over techs is needed for tech A, arithmetic is calculated for every tech
    - if a value shifted by one timestep is needed at t1, it is calculated at t0 only.

    Cases use one-dimensional arrays over `techs` or `timesteps`, written as lists.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def parsing_kwargs(cls, dummy_model_data, dummy_model_math):
        attrs = eval_attrs.EvalAttrs(
            input_data=dummy_model_data, equation_name="foo", math=dummy_model_math
        )
        return {"return_type": "array", "attrs": attrs}

    @pytest.mark.parametrize("fixture", ["expression_sum", "where_any"])
    def test_reduction_reads_all_reduced_members(
        self, request, fixture, dummy_model_data
    ):
        """A sum needs every value it adds up."""
        helper = request.getfixturevalue(fixture)
        where = dummy_model_data.with_inf_as_bool  # nodes x techs
        inner = helper.inner_where(where, over=dummy_model_data.techs)
        assert inner.equals(where.any("techs"))

    def test_reduce_carrier_dim_reads_carriers_of_needed_indexes(
        self, expression_reduce_carrier_dim, dummy_model_data
    ):
        """A sum over carriers needs only the carriers the tech actually has."""
        where = _over(dummy_model_data, "techs", [True, False, False, False])
        inner = expression_reduce_carrier_dim.inner_where(where, "out")
        expected = dummy_model_data.carrier_out & (dummy_model_data.techs == "foobar")
        assert inner.equals(expected.transpose(*inner.dims))

    @pytest.mark.parametrize(
        ("needed", "shift", "expected"),
        [
            ([False, True, False, False], 1, [True, False, False, False]),
            ([True, False, False, False], -1, [False, True, False, False]),
            ([True, False, False, False], 1, [False, False, False, True]),  # wraps
        ],
    )
    def test_roll_reads_shifted_index(
        self, expression_roll, dummy_model_data, needed, shift, expected
    ):
        """A shifted value needs the value it was shifted from."""
        inner = expression_roll.inner_where(
            _over(dummy_model_data, "techs", needed), techs=shift
        )
        assert inner.equals(_over(dummy_model_data, "techs", expected))

    @pytest.mark.parametrize(
        ("needed", "expected"),
        [
            ([True, False, False, False], [True, True, False, False]),
            ([False, True, False, False], [False, True, True, False]),
            ([False, False, False, True], [False, False, False, True]),  # no wrap
        ],
    )
    def test_sum_next_n_reads_window(
        self, expression_sum_next_n, dummy_model_data, needed, expected
    ):
        """A sum over the next N steps needs those N steps, and none past the last step."""
        inner = expression_sum_next_n.inner_where(
            _over(dummy_model_data, "timesteps", needed), dummy_model_data.timesteps, 2
        )
        assert inner.equals(_over(dummy_model_data, "timesteps", expected))

    @pytest.mark.parametrize(
        ("needed", "expected"),
        [
            # lookup_techs: foobar -> foobar, foobaz -> NaN, barfoo -> foobaz, bazfoo -> NaN
            ([True, True, True, True], [True, True, False, False]),
            ([False, False, True, False], [False, True, False, False]),
            ([False, True, False, True], [False, False, False, False]),
        ],
    )
    def test_select_from_lookup_arrays_reads_looked_up_index(
        self, expression_select_from_lookup_arrays, dummy_model_data, needed, expected
    ):
        """A looked-up value needs only the value it looks up."""
        inner = expression_select_from_lookup_arrays.inner_where(
            _over(dummy_model_data, "techs", needed),
            techs=dummy_model_data.lookup_techs,
        )
        assert inner.equals(_over(dummy_model_data, "techs", expected))

    def test_where_reads_own_index_where_condition(
        self, expression_where, dummy_model_data
    ):
        """A filtered value is only needed where the filter is True."""
        inner = expression_where.inner_where(
            _over(dummy_model_data, "techs", [True, True, False, False]),
            _over(dummy_model_data, "techs", [False, True, True, np.nan]),
        )
        assert inner.equals(
            _over(dummy_model_data, "techs", [False, True, False, False])
        )

    def test_group_sum_reads_members_of_valid_groups(
        self, expression_group_sum, dummy_model_data
    ):
        """A group total needs the values of all members of its group."""
        groupby = _over(
            dummy_model_data, "techs", ["group_1", np.nan, "group_1", "group_2"]
        )
        where = xr.DataArray([True, False], coords={"new_dim": ["group_1", "group_2"]})
        inner = expression_group_sum.inner_where(where, groupby, where.new_dim)
        assert inner.equals(
            _over(dummy_model_data, "techs", [True, False, True, False])
        )

    def test_group_datetime_reads_timesteps_of_valid_groups(
        self, expression_group_datetime, dummy_model_data
    ):
        """A total per hour needs only the timesteps in the hours that are needed."""
        where = xr.DataArray([False, False, True, False], coords={"hour": [0, 1, 2, 3]})
        inner = expression_group_datetime.inner_where(
            where, dummy_model_data.timesteps, where.hour
        )
        assert inner.equals(
            _over(dummy_model_data, "timesteps", [False, False, True, False])
        )

    def test_own_index_only(self, expression_map_dim, dummy_model_data):
        """A helper that does not move values needs exactly what its result needs."""
        where = dummy_model_data.with_inf_as_bool
        assert expression_map_dim.inner_where(where).equals(where)

    def test_no_operand(self, expression_get_val_at_index, dummy_model_data):
        """A helper without an operand has nothing to apply a `where` array to."""
        with pytest.raises(exceptions.BackendError, match="has no operand"):
            expression_get_val_at_index.inner_where(dummy_model_data.with_inf_as_bool)
