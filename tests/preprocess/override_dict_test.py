import pytest

from calliope import exceptions
from calliope.preprocess.model_definition import _parse_override_dict


def test_parse_override_dict_yaml_string():
    assert _parse_override_dict("config:\n  solver: highs\n") == {
        "config": {"solver": "highs"}
    }


def test_parse_override_dict_json_string():
    assert _parse_override_dict('{"config": {"solver": "highs"}}') == {
        "config": {"solver": "highs"}
    }


def test_parse_override_dict_passthrough():
    override = {"config": {"solver": "highs"}}
    assert _parse_override_dict(override) is override
    assert _parse_override_dict(None) is None


def test_parse_override_dict_rejects_non_mapping_string():
    with pytest.raises(exceptions.ModelError, match="must parse"):
        _parse_override_dict("- just\n- a\n- list\n")


def test_parse_override_dict_rejects_other_types():
    with pytest.raises(TypeError, match="dict or YAML/JSON string"):
        _parse_override_dict(42)
