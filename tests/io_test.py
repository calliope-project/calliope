from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest  # noqa: F401
import ruamel.yaml as ruamel_yaml
import xarray as xr

import calliope
import calliope.io
from calliope import exceptions
from calliope.attrdict import AttrDict

from .common.util import build_test_model as build_model
from .common.util import check_error_or_warning

# Attributes that need (de)serialising to survive a netCDF round trip.
VAR_ATTRS = {
    "bool_a": True,
    "bool_b": False,
    "none": None,
    "dict": {"foo": {"a": 1}},
    "attrdict": calliope.AttrDict({"foo": {"a": 1}}),
    "set": set(["foo", "bar"]),
    "set_1_item": set(["foo"]),
    "list": ["foo", "bar"],
    "list_1_item": ["foo"],
}
# Same keys and types as VAR_ATTRS but different values, so that attrs ending up on
# the wrong object are detected. `None` is the only value that cannot differ.
COORD_ATTRS = {
    "bool_a": False,
    "bool_b": True,
    "none": None,
    "dict": {"bar": {"b": 2}},
    "attrdict": calliope.AttrDict({"bar": {"b": 2}}),
    "set": set(["baz", "qux"]),
    "set_1_item": set(["baz"]),
    "list": ["baz", "qux"],
    "list_1_item": ["baz"],
}
# Placement: (dataset, array name or None for the dataset itself, attrs to add)
ATTR_TARGETS = [
    ("inputs", None, VAR_ATTRS),
    ("inputs", "source_use_max", VAR_ATTRS),
    ("results", "flow_cap", VAR_ATTRS),
    ("inputs", "techs", COORD_ATTRS),
    ("results", "nodes", COORD_ATTRS),
]


class TestIO:
    @pytest.fixture(scope="module")
    def model(self):
        "Solved model plus dummy attrs for testing."
        model = calliope.examples.national_scale()
        model.build()
        model.solve()
        for ds, name, attrs in ATTR_TARGETS:
            dataset = getattr(model, ds)
            if name is None:
                dataset.attrs = deepcopy(attrs)
            else:
                target = dataset.coords if name in dataset.coords else dataset
                target[name] = dataset[name].assign_attrs(**deepcopy(attrs))
        return model

    @pytest.fixture(scope="module")
    def model_file(self, tmp_path_factory, model):
        out_path = tmp_path_factory.mktemp("data") / "model.nc"
        model.to_netcdf(out_path)
        return out_path

    @pytest.fixture(scope="module")
    def model_from_file(self, model_file):
        return calliope.read_netcdf(model_file)

    @pytest.fixture(scope="module")
    def model_csv_dir(self, tmp_path_factory, model):
        out_path = tmp_path_factory.mktemp("data") / "csvs"
        model.to_csv(out_path)
        return out_path

    # model_file ensures the in-memory model has also gone through `to_netcdf`
    @pytest.mark.parametrize("model_name", ["model", "model_from_file"])
    @pytest.mark.parametrize(
        ("ds", "name", "expected"),
        ATTR_TARGETS,
        ids=[f"{ds}-{name or 'dataset'}" for ds, name, _ in ATTR_TARGETS],
    )
    def test_attrs_round_trip(
        self, request, model_file, model_name, ds, name, expected
    ):
        """Attrs keep their values and types after saving (in memory) and reloading (from file)."""
        dataset = getattr(request.getfixturevalue(model_name), ds)
        attrs = dataset.attrs if name is None else dataset[name].attrs
        # Arrays can also carry calliope's own attrs (e.g. `obj_type`), so compare only ours.
        assert {k: attrs.get(k, "MISSING") for k in expected} == expected
        for attr, expected_val in expected.items():
            assert isinstance(attrs[attr], type(expected_val))

    @pytest.mark.parametrize(
        ("serialisation_list_name", "list_elements"),
        [
            ("serialised_bools", ["bool_a", "bool_b"]),
            ("serialised_nones", ["none"]),
            ("serialised_dicts", ["dict", "attrdict"]),
            ("serialised_sets", ["set", "set_1_item"]),
            ("serialised_single_element_list", ["list_1_item", "set_1_item"]),
        ],
    )
    def test_serialisation_lists(
        self, model_file, serialisation_list_name, list_elements
    ):
        """Saved files list which attrs need converting back to their original type."""
        with xr.open_dataset(model_file, group="inputs") as raw_inputs:
            serialisation_list = calliope.io._pop_serialised_list(
                raw_inputs.attrs, serialisation_list_name
            )
        assert not set(serialisation_list).symmetric_difference(list_elements)

    @pytest.mark.parametrize(
        "attrs", [{"foo": [1]}, {"foo": [None]}, {"foo": [1, "bar"]}, {"foo": set([1])}]
    )
    def test_non_strings_in_serialised_lists(self, attrs):
        """Sequences of non-string values cannot be serialised."""
        with pytest.raises(TypeError) as excinfo:
            calliope.io._serialise(attrs)
        assert check_error_or_warning(
            excinfo,
            f"Cannot serialise a sequence of values stored in a model attribute unless all values are strings, found: {attrs['foo']}",
        )

    def test_config_reload(self, model_from_file, model):
        """The model config is unchanged after reloading from file."""
        assert model_from_file.config.model_dump() == model.config.model_dump()

    def test_save_read_solve_save_netcdf(self, tmp_path, model_file):
        """A reloaded model can be rebuilt, re-solved and saved again."""
        model_from_disk = calliope.read_netcdf(model_file)
        # Simulate a re-run via the backend
        model_from_disk.build()
        model_from_disk.solve(force=True)

        out_path = tmp_path / "model.nc"
        model_from_disk.to_netcdf(out_path)
        assert out_path.is_file()

    def test_save_csv(self, model, model_csv_dir):
        """Every input array is saved to its own CSV file."""
        expected = {f"inputs_{name}.csv" for name in model.inputs.data_vars}
        assert not expected.difference(p.name for p in model_csv_dir.iterdir())

    def test_save_csv_existing_dir(self, model, model_csv_dir):
        """Saving to an existing CSV directory needs `allow_overwrite`."""
        with pytest.raises(FileExistsError):
            model.to_csv(model_csv_dir)
        model.to_csv(model_csv_dir, allow_overwrite=True)

    @pytest.mark.parametrize("dropna", [True, False])
    def test_save_csv_dropna(self, tmp_path, model, dropna):
        """NaN values are dropped from CSV files only if `dropna` is True."""
        model.to_csv(tmp_path / "csvs", dropna=dropna)
        output_file = tmp_path / "csvs" / "inputs_flow_cap_max_systemwide.csv"
        assert ("demand_power" in output_file.read_text()) is not dropna

    def test_save_csv_not_optimal(self, tmp_path):
        """Saving CSVs of a non-optimal solution warns that only inputs are saved."""
        model = build_model({"techs.test_supply_elec.flow_cap_max": 1}, "simple_supply")
        model.build()
        with pytest.warns(
            calliope.exceptions.BackendWarning, match="Model solution was non-optimal"
        ):
            model.solve(force=True)

        with pytest.warns(exceptions.ModelWarning):
            model.to_csv(tmp_path / "out_dir", dropna=False)

    def test_save_lp(self, tmp_path, model):
        """The built optimisation problem can be saved as an LP file."""
        out_path = tmp_path / "model.lp"
        model.backend.to_lp(out_path)
        assert "variables(flow_cap)" in out_path.read_text()

    def test_save_per_spore(self, tmp_path):
        """SPORES results can be saved as one file per SPORE instead of a single file."""
        model = calliope.examples.national_scale(scenario="spores")
        model.build()
        model.solve(spores={"save_per_spore_path": tmp_path})

        for i in ["0", "1", "2", "3"]:
            assert (tmp_path / f"spore_{i}.nc").is_file()
        assert not (tmp_path / "output.nc").exists()


class TestYaml:
    TEST_TEXT = {
        "simple_nested": """
somekey.nested: 1
anotherkey: 2
""",
        "triple_nested": """
foo:
    bar: 1
    baz: 2
    nested:
        value: 5
""",
        "complex_commented": """
# a comment
a: 1
b: 2
# a comment about `c`
c:  # a comment inline with `c`
    x: foo  # a comment on foo

    #
    y: bar  #
    z:
        I: 1
        II: 2
d:
e: False
""",
        "nested_string": "a.b.c: 1\na.b.foo: 2\nb.a.c.bar: foo",
    }

    TEST_EXPECTED: dict[str, dict] = {
        "simple_nested": {"somekey": {"nested": 1}, "anotherkey": 2},
        "triple_nested": {"foo": {"bar": 1, "baz": 2, "nested": {"value": 5}}},
        "complex_commented": {
            "a": 1,
            "b": 2,
            "c": {"x": "foo", "y": "bar", "z": {"I": 1, "II": 2}},
            "d": None,
            "e": False,
        },
        "nested_string": {
            "a": {"b": {"c": 1, "foo": 2}},
            "b": {"a": {"c": {"bar": "foo"}}},
        },
    }

    @pytest.fixture(
        params=["simple_nested", "triple_nested", "complex_commented", "nested_string"]
    )
    def test_group(self, request) -> str:
        return request.param

    @pytest.fixture
    def yaml_text(self, test_group) -> str:
        return self.TEST_TEXT[test_group]

    @pytest.fixture
    def expected_dict(self, test_group) -> dict:
        return self.TEST_EXPECTED[test_group]

    @pytest.fixture
    def dummy_imported_file(self, tmp_path) -> Path:
        file = tmp_path / "test_import.yaml"
        text = """
# Comment
import_key_a.nested: 1
import_key_b: 2
import_key_c: [1, 2, 3]
        """
        file.write_text(text)
        return file

    def test_text_read(self, yaml_text, expected_dict):
        """Loading from text strings should be correct."""
        read = calliope.io.read_rich_yaml(yaml_text)
        assert read == expected_dict

    def test_file_read(self, test_group, yaml_text, expected_dict, tmp_path):
        """Loading from files should be correct."""
        file = tmp_path / f"{test_group}.yaml"
        file.write_text(yaml_text)
        read = calliope.io.read_rich_yaml(file)
        assert read == expected_dict

    @pytest.mark.parametrize(
        "bad_import",
        [
            "import: ['somefile.yaml']\n",
            "import: ['somefile.yaml', 'other_file.yaml']\n",
        ],
    )
    def test_text_import_error(self, yaml_text, bad_import):
        """Text inputs that attempt to import files should raise an error."""
        with pytest.raises(
            ValueError, match="Imports are not possible for non-file yaml inputs."
        ):
            calliope.io.read_rich_yaml(bad_import + yaml_text)

    def test_import(self, test_group, yaml_text, dummy_imported_file):
        """Imported files relative to the main file should load correctly."""
        file = dummy_imported_file.parent / f"{test_group}_relative.yaml"
        import_text = f"""
import:
    - {dummy_imported_file.name}
"""
        file.write_text(import_text + yaml_text)
        d = calliope.io.read_rich_yaml(file)

        assert "import_key_a.nested" in d.keys_nested()
        assert d.get_key("import_key_b") == 2
        assert d["import_key_c"] == [1, 2, 3]

    def test_invalid_import_type_error(
        self, test_group, yaml_text, dummy_imported_file
    ):
        file = dummy_imported_file.parent / f"{test_group}_invalid_import_type.yaml"
        import_text = f"""import: {dummy_imported_file.name}\n"""
        file.write_text(import_text + yaml_text)

        with pytest.raises(ValueError) as excinfo:  # noqa: PT011, false positive
            calliope.io.read_rich_yaml(file)
        assert check_error_or_warning(excinfo, "`import` must be a list.")

    def test_duplicate_dot_string_error(self):
        """Duplicate entries should result in an error."""
        yaml_string = "a.b.c: 1\na.b.c: 2"
        with pytest.raises(ruamel_yaml.constructor.DuplicateKeyError):
            calliope.io.read_rich_yaml(yaml_string)

    def test_simple_invalid_yaml(self):
        yaml_string = "1 this is not valid yaml"
        with pytest.raises(ValueError) as excinfo:  # noqa: PT011, false positive
            calliope.io.read_rich_yaml(yaml_string)
        assert check_error_or_warning(excinfo, "Could not parse <yaml string> as YAML")

    def test_parser_error(self):
        with pytest.raises(ruamel_yaml.YAMLError):
            calliope.io.read_rich_yaml(
                """
            foo: bar
            baz: 1
                - foobar
                bar: baz

            """
            )

    def test_as_dict_with_sublists(self):
        """Lists should not be converted to AttrDict."""
        d = calliope.io.read_rich_yaml("a: [{x: 1}, {y: 2}]")
        dd = d.as_dict()
        assert dd["a"][0]["x"] == 1
        assert all([isinstance(dd["a"][0], dict), not isinstance(dd["a"][0], AttrDict)])

    def test_replacement_null_from_file(self):
        yaml_dict = calliope.io.read_rich_yaml(
            """
            A.B.C: 10
            A.B:
                E: 20
            C: "foobar"
        """
        )
        replacement = calliope.io.read_rich_yaml("C._REPLACE_: null")
        yaml_dict.union(replacement, allow_override=True, allow_replacement=True)
        assert yaml_dict.C is None

    def test_to_yaml_roundtrip(self, expected_dict):
        """Saving to a file should result in no data loss."""
        yaml_text = calliope.io.to_yaml(expected_dict)
        reloaded = calliope.io.read_rich_yaml(yaml_text)
        assert reloaded == expected_dict

    def test_to_yaml_multiline_string(self):
        """A string with newlines is written as a literal block, not with escaped newlines."""
        data = {"where": "a AND\n  b", "equations": [{"expression": "x\n+ y"}]}
        yaml_text = calliope.io.to_yaml(data)

        assert "\\n" not in yaml_text
        assert "where: |-\n  a AND\n    b\n" in yaml_text
        assert calliope.io.read_rich_yaml(yaml_text) == data

    def test_to_yaml_shared_writer_has_no_state_leak(self):
        """The shared YAML writer keeps the same output for repeated and interleaved calls."""
        multiline = {"where": "a AND\n  b"}
        plain = {"name": "plain", "list": [1, 2]}
        first = calliope.io.to_yaml(multiline)
        plain_text = calliope.io.to_yaml(plain)

        assert calliope.io.to_yaml(multiline) == first
        assert calliope.io.to_yaml(plain) == plain_text
        assert "name: plain\n" in plain_text
        assert "\\n" not in first

    def test_to_yaml_complex(self, tmp_path, yaml_text):
        """Saving to a file/string should handle special cases."""
        yaml_dict = calliope.io.read_rich_yaml(yaml_text)
        yaml_dict.set_key("numpy.some_int", np.int32(10))
        yaml_dict.set_key("numpy.some_float", np.float64(0.5))
        yaml_dict.a_list = [0, 1, 2]

        out_file = tmp_path / "test.yaml"
        calliope.io.to_yaml(yaml_dict, path=out_file)

        result = out_file.read_text()

        assert "some_int: 10" in result
        assert "some_float: 0.5" in result
        assert "a_list:\n- 0\n- 1\n- 2" in result
