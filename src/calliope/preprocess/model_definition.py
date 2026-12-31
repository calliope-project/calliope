# Copyright (C) since 2013 Calliope contributors listed in AUTHORS.
# Licensed under the Apache 2.0 License (see LICENSE file).
"""Preprocessing of model definition into a unified dictionary."""

import logging
from pathlib import Path

from calliope import exceptions
from calliope.attrdict import AttrDict
from calliope.preprocess.model_math import initialise_math
from calliope.schemas import CalliopeAttrs
from calliope.util.tools import listify

LOGGER = logging.getLogger(__name__)


def prepare_model_definition(
    model_definition: dict,
    scenario: str | None = None,
    override_dict: dict | None = None,
    math_dict: dict | None = None,
    definition_path: str | Path | None = None,
    **kwargs,
) -> CalliopeAttrs:
    """Arrange model definition data following our standardised order of priority.

    Should always be called when defining calliope models from configuration files.
    The order of priority is:

    - init_kwargs > override_dict > scenarios > data section > template

    Args:
        model_definition (dict): model definition dictionary.
        scenario (str | None, optional): scenario to run. Defaults to None.
        override_dict (dict | None, optional): additional overrides. Defaults to None.
        math_dict (dict | None, optional):
            Additional math definitions to apply after loading the math paths.
            Defaults to None.
        definition_path (Path | None): If given, path relative to which referenced files will be loaded.
        **kwargs: Initialisation overrides.

    Returns:
        CalliopeAttrs: validated model attributes.
    """
    # Apply overrides and similar modifications 'on top' of the given definition
    model_def_dict, applied_overrides = _load_scenario_overrides(
        model_definition, scenario, override_dict
    )
    model_def_dict = TemplateSolver(model_def_dict).resolved_data
    model_def_dict.union({"config.init": kwargs}, allow_override=True)

    # Validate the model definition and generate pydantic models

    config = model_def_dict.pop("config")
    definition = model_def_dict
    math = initialise_math(config.init.get("math_paths"), definition_path)
    if math_dict:
        math.union(math_dict, allow_override=True)

    inputs = {
        "config": config,
        "definition": definition,
        "math": {"init": math},
        "runtime": {"applied_overrides": applied_overrides, "scenario": scenario},
    }
    return CalliopeAttrs(**inputs)


def _load_scenario_overrides(
    model_definition: dict,
    scenario: str | None = None,
    override_dict: dict | None = None,
) -> tuple[AttrDict, str]:
    """Apply user-defined overrides to the model definition.

    The order of priority is: override_dict > scenario > model definition.
    Higher priorities may alter attributes of lower ones.

    Args:
        model_definition (dict):
            Model definition dictionary.
        scenario (str | None, optional): Scenario(s) to apply, comma separated.
            e.g.: 'my_scenario_name' or 'override1,override2'.
            Defaults to None.
        override_dict (dict | None, optional):
            Overrides to apply _after_ `scenario` overrides.
            Defaults to None.

    Returns:
        tuple[AttrDict, str]:
            1. Model definition with overrides applied.
            2. Expansion of scenarios (which are references to model overrides) into a list of named override(s) that have been applied.
    """
    initial_model_def = AttrDict(model_definition)
    model_def = initial_model_def.copy()
    user_overrides = AttrDict(override_dict)

    # 1. Collect the available scenarios and overrides.
    scenario_defs = _pop_scenario_sections(model_def)
    scenario_defs.union(
        _pop_scenario_sections(user_overrides),
        allow_override=True,
        allow_replacement=True,
    )

    # 2. Apply the requested scenario.
    applied_overrides: list[str] = []
    if scenario is not None:
        overrides = scenario_defs.get("overrides", {})
        applied_overrides = _load_overrides_from_scenario(
            scenario, overrides, scenario_defs.get("scenarios", {})
        )
        LOGGER.info(
            f"(scenarios, {scenario} ) | Applying the following overrides: {applied_overrides}."
        )
        model_def.union(
            _combine_overrides(overrides, applied_overrides),
            allow_override=True,
            allow_replacement=True,
        )

    # 3. Apply override_dict last, as it has the highest priority.
    model_def.union(user_overrides, allow_override=True, allow_replacement=True)

    if "locations" in model_def:
        # TODO: remove in v0.7.1
        exceptions.warn(
            "`locations` has been renamed to `nodes` and will stop working "
            "in v0.7.1. Please update your model configuration accordingly.",
            FutureWarning,
        )
        model_def["nodes"] = model_def.pop("locations")

    _log_overrides(initial_model_def, model_def)

    return model_def, ";".join(applied_overrides)


def _pop_scenario_sections(definition: AttrDict) -> AttrDict:
    """Remove the `scenarios` and `overrides` sections from a definition and return them."""
    sections = AttrDict()
    for name in ("scenarios", "overrides"):
        if name in definition:
            sections[name] = definition.pop(name)
    return sections


def _combine_overrides(overrides: AttrDict, names: list[str]) -> AttrDict:
    """Merge the named overrides, which must not define the same key twice."""
    combined = AttrDict()
    for name in names:
        try:
            combined.union(overrides[name], allow_override=False)
        except KeyError as e:
            raise exceptions.ModelError(
                f"{str(e)[1:-1]}. Already specified but defined again in override `{name}`."
            )

    return combined


def _load_overrides_from_scenario(
    scenario: str, overrides: dict, scenarios: dict
) -> list[str]:
    """Efficiently expand scenarios into unique overrides in first-seen order.

    Solves the scenario tree and ensures it is a direct acyclic graph:
    - Valid:
        - A -> B -> C
        - A -> B -> D and A -> C -> D (D is expanded once)
    - Invalid cycles:
        - A -> A
        - A -> B -> C -> B (nested cycle)
    """
    active: set[str] = set()  # scenarios being currently expanded (dupes are cyclic)
    completed: set[str] = set()  # scenarios successfully expanded
    traversal: list[str] = []  # current scenario path being travelled
    resolved_overrides: dict[str, None] = {}  # ordered set of override names

    def expand(name: str) -> None:
        if name in active:
            raise exceptions.ModelError(
                f"(scenarios, {name}) | Circular scenario reference detected: "
                f"{' -> '.join([*traversal, name])}."
            )

        if name in completed:
            return

        if name in scenarios:
            LOGGER.info("Loading overrides from scenario: %s", name)
            entries = listify(scenarios[name])
        else:
            entries = name.split(",")

        active.add(name)
        traversal.append(name)

        for entry in entries:
            if isinstance(entry, dict):
                raise exceptions.ModelError(
                    f"(scenarios, {name}) | Scenario definition must "
                    "be a list of override or other scenario names."
                )

            if entry in scenarios:
                expand(entry)
            elif entry in overrides:
                resolved_overrides[entry] = None
            else:
                raise exceptions.ModelError(
                    f"(scenarios, {name}) | Unrecognised override name: {entry}."
                )

        traversal.pop()
        active.remove(name)
        completed.add(name)

    expand(scenario)
    return list(resolved_overrides)


def _log_overrides(init_model_def: AttrDict, overridden_model_def: AttrDict) -> None:
    init_model_def_flat = init_model_def.as_dict_flat()
    for key, val in overridden_model_def.as_dict_flat().items():
        if key in init_model_def_flat and init_model_def_flat[key] != val:
            message = (
                f"Override applied to `{key}`: {init_model_def_flat[key]} -> {val}"
            )
        elif key not in init_model_def_flat:
            message = f"New model config from override: `{key}`={val}"
        else:
            continue
        LOGGER.debug(message)


class TemplateSolver:
    """Resolves templates before they reach Calliope models."""

    TEMPLATES_SECTION: str = "templates"
    TEMPLATE_CALL: str = "template"

    def __init__(self, data: AttrDict):
        """Initialise the solver."""
        self._raw_templates: AttrDict = data.get_key(self.TEMPLATES_SECTION, AttrDict())
        self._raw_data: AttrDict = data
        self.resolved_templates: AttrDict
        self.resolved_data: AttrDict
        self._resolve()

    def _resolve(self):
        """Fill in template references and remove template definitions and calls."""
        self.resolved_templates = AttrDict()
        for key, value in self._raw_templates.items():
            if not isinstance(value, dict):
                raise exceptions.ModelError("Template definitions must be YAML blocks.")
            self.resolved_templates[key] = self._resolve_template(key)
        self.resolved_data = self._resolve_data(self._raw_data)

    def _resolve_template(self, name: str, stack: None | set[str] = None) -> AttrDict:
        """Resolves templates recursively.

        Catches circular template definitions.
        """
        if stack is None:
            stack = set()
        elif name in stack:
            raise exceptions.ModelError(
                f"Circular template reference detected for '{name}'."
            )
        stack.add(name)

        result = AttrDict()
        raw_data = self._raw_templates[name]
        if self.TEMPLATE_CALL in raw_data:
            # Current template takes precedence when overriding values
            inherited_name = raw_data[self.TEMPLATE_CALL]
            if inherited_name in self.resolved_templates:
                inherited_data = self.resolved_templates[inherited_name]
            else:
                inherited_data = self._resolve_template(inherited_name, stack)
            result.union(inherited_data)

        local_data = {k: raw_data[k] for k in raw_data.keys() - {self.TEMPLATE_CALL}}
        result.union(local_data, allow_override=True)

        stack.remove(name)
        return result

    def _resolve_data(self, section, level: int = 0):
        if isinstance(section, dict):
            if self.TEMPLATES_SECTION in section:
                if level != 0:
                    raise exceptions.ModelError(
                        "Template definitions must be placed at the top level of the YAML file."
                    )
            if self.TEMPLATE_CALL in section:
                template = self.resolved_templates[section[self.TEMPLATE_CALL]].copy()
            else:
                template = AttrDict()

            local = AttrDict()
            for key in section.keys():
                if key not in [self.TEMPLATE_CALL, self.TEMPLATES_SECTION]:
                    local[key] = self._resolve_data(section[key], level=level + 1)

            # Local values have priority.
            template.union(local, allow_override=True)
            result = template
        else:
            result = section
        return result
