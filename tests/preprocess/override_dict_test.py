import pytest

from calliope.preprocess.model_definition import _validate_override_dict


def test_validate_override_dict_passthrough():
    override = {"config": {"solver": "highs"}}
    assert _validate_override_dict(override) is override
    assert _validate_override_dict(None) is None


@pytest.mark.parametrize(
    "override_dict",
    [
        "config:\n  solver: highs\n",
        '{"config": {"solver": "highs"}}',
        42,
    ],
)
def test_validate_override_dict_rejects_non_dict(override_dict):
    with pytest.raises(TypeError, match="override_dict must be a dict"):
        _validate_override_dict(override_dict)
