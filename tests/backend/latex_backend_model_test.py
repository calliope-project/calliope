import logging
import textwrap

import pytest
import xarray as xr

from calliope import exceptions
from calliope.backend import latex_backend_model
from calliope.schemas import math_schema

from ..common.util import check_error_or_warning


@pytest.fixture
def temp_dummy_latex_backend_model(dummy_model_data, dummy_model_math, default_config):
    """Function scoped model definition to avoid cross-test contamination."""
    return latex_backend_model.LatexBackendModel(
        dummy_model_data, dummy_model_math, default_config.build
    )


class TestLatexBackendModel:
    def test_inputs(self, dummy_latex_backend_model, dummy_model_data):
        assert dummy_latex_backend_model.inputs.equals(dummy_model_data)

    @pytest.mark.parametrize(
        "backend_obj", ["valid_latex_backend", "dummy_latex_backend_model"]
    )
    def test_add_parameter(self, request, backend_obj):
        backend_model = request.getfixturevalue(backend_obj)
        backend_model.add_parameter("param", xr.DataArray(1), {})
        assert backend_model.parameters["param"] == xr.DataArray(1)
        assert "param" in backend_model.math.parsing_components["where"]["inputs"]

    @pytest.mark.parametrize(
        "backend_obj", ["valid_latex_backend", "dummy_latex_backend_model"]
    )
    def test_add_variable(self, request, dummy_model_data, backend_obj):
        backend_model = request.getfixturevalue(backend_obj)
        backend_model.add_variable(
            "var",
            {
                "foreach": ["nodes", "techs"],
                "where": "with_inf",
                "bounds": {"min": 0, "max": 1},
                "domain": "real",
            },
        )
        # some null values might be introduced by the foreach array, so we just check the upper bound
        assert (
            backend_model.variables["var"].sum()
            <= dummy_model_data.with_inf_as_bool.sum()
        )
        assert "var" in backend_model.math.parsing_components["where"]["results"]
        assert backend_model.math_strings["variables"]["var"]
        assert (
            backend_model.variables["var"].attrs["math_repr"]
            == r"\textbf{var}_\text{node,tech}"
        )

    def test_add_variable_not_valid(self, valid_latex_backend):
        valid_latex_backend.add_variable(
            "invalid_var",
            {
                "foreach": ["nodes", "techs"],
                "where": "False",
                "bounds": {"min": 0, "max": 1},
                "domain": "real",
            },
        )
        # some null values might be introduced by the foreach array, so we just check the upper bound
        assert not valid_latex_backend.variables["invalid_var"].sum()
        assert (
            "invalid_var"
            in valid_latex_backend.math.parsing_components["where"]["results"]
        )
        assert not valid_latex_backend.math_strings["variables"]["invalid_var"]

    @pytest.mark.parametrize(
        "backend_obj", ["valid_latex_backend", "dummy_latex_backend_model"]
    )
    def test_add_expression(self, request, dummy_model_data, backend_obj):
        backend_model = request.getfixturevalue(backend_obj)
        backend_model.add_global_expression(
            "expr",
            {
                "foreach": ["nodes", "techs"],
                "where": "multi_dim_var",
                "equations": [{"expression": "multi_dim_var + no_dims"}],
            },
        )
        # some null values might be introduced by the foreach array, so we just check the upper bound
        assert (
            backend_model.global_expressions["expr"].sum()
            <= dummy_model_data.with_inf_as_bool.sum()
        )
        assert "expr" in backend_model.math.parsing_components["where"]["results"]
        math_string = backend_model.math_strings["global_expressions"]["expr"]
        assert math_string
        assert (
            r"\textbf{expr}_\text{node,tech} = "
            r"\textbf{multi_dim_var}_\text{node,tech} + \textit{no_dims}"
            in math_string
        )

    @pytest.mark.parametrize(
        "backend_obj", ["valid_latex_backend", "dummy_latex_backend_model"]
    )
    def test_add_expression_with_variable_in_where(
        self, request, dummy_model_data, backend_obj
    ):
        backend_model = request.getfixturevalue(backend_obj)
        backend_model.add_global_expression(
            "var_init_expr",
            {
                "foreach": ["nodes", "techs"],
                "where": "with_inf",
                "equations": [{"expression": "multi_dim_var + no_dims"}],
            },
        )
        # some null values might be introduced by the foreach array, so we just check the upper bound
        assert (
            backend_model.global_expressions["var_init_expr"].sum()
            <= dummy_model_data.with_inf_as_bool.sum()
        )
        assert (
            "var_init_expr" in backend_model.math.parsing_components["where"]["results"]
        )
        assert backend_model.math_strings["global_expressions"]["var_init_expr"]

    def test_add_expression_multiple_equations_with_lhs(
        self, temp_dummy_latex_backend_model
    ):
        temp_dummy_latex_backend_model._load_inputs()
        temp_dummy_latex_backend_model.add_variable(
            "multi_dim_var",
            {
                "foreach": ["nodes", "techs"],
                "where": "with_inf",
                "bounds": {"min": 0, "max": 1},
                "domain": "real",
            },
        )
        temp_dummy_latex_backend_model.add_global_expression(
            "my_expr",
            {
                "foreach": ["nodes", "techs"],
                "where": "with_inf",
                "equations": [
                    {"expression": "multi_dim_var + 1", "where": "with_inf"},
                    {"expression": "multi_dim_var + 2", "where": "not with_inf"},
                ],
            },
        )
        math_string = temp_dummy_latex_backend_model.math_strings["global_expressions"][
            "my_expr"
        ]
        assert (
            r"\qquad \textbf{my_expr}_\text{node,tech} = "
            r"\textbf{multi_dim_var}_\text{node,tech} + 1\\[2em]"
            in math_string
        )
        assert (
            r"\qquad \textbf{my_expr}_\text{node,tech} = "
            r"\textbf{multi_dim_var}_\text{node,tech} + 2\\[2em]"
            in math_string
        )
        doc = temp_dummy_latex_backend_model.generate_math_doc(format="md")
        assert (
            r"\textbf{my\_expr}_\text{node,tech} = "
            r"\textbf{multi\_dim\_var}_\text{node,tech} + 1"
            in doc
        )

    @pytest.mark.parametrize(
        "backend_obj", ["valid_latex_backend", "dummy_latex_backend_model"]
    )
    def test_add_constraint(self, request, dummy_model_data, backend_obj):
        backend_model = request.getfixturevalue(backend_obj)
        backend_model.add_constraint(
            "constr",
            {
                "foreach": ["nodes", "techs"],
                "where": "with_inf",
                "equations": [{"expression": "multi_dim_var >= no_dims"}],
                "active": True,
            },
        )
        # some null values might be introduced by the foreach array, so we just check the upper bound
        assert (
            backend_model.constraints["constr"].sum()
            <= dummy_model_data.with_inf_as_bool.sum()
        )
        assert "constr" not in backend_model.math.parsing_components["expression"]
        assert "constr" not in set().union(
            *backend_model.math.parsing_components["where"].values()
        )
        assert backend_model.math_strings["constraints"]["constr"]

    @pytest.mark.parametrize(
        "backend_obj", ["valid_latex_backend", "dummy_latex_backend_model"]
    )
    def test_add_constraint_with_variable_and_expression_in_where(
        self, request, dummy_model_data, backend_obj
    ):
        backend_model = request.getfixturevalue(backend_obj)
        backend_model.add_constraint(
            "var_init_constr",
            {
                "foreach": ["nodes", "techs"],
                "where": "multi_dim_var and multi_dim_expr",
                "equations": [{"expression": "no_dim_var >= multi_dim_var"}],
            },
        )
        # some null values might be introduced by the foreach array, so we just check the upper bound
        assert (
            backend_model.constraints["var_init_constr"].sum()
            <= dummy_model_data.with_inf_as_bool.sum()
        )
        assert (
            "var_init_constr" not in backend_model.math.parsing_components["expression"]
        )
        assert "var_init_constr" not in set().union(
            *backend_model.math.parsing_components["where"].values()
        )

        assert backend_model.math_strings["constraints"]["var_init_constr"]

    def test_add_constraint_not_valid(self, valid_latex_backend):
        valid_latex_backend.add_constraint(
            "invalid_constr",
            {
                "foreach": ["nodes", "techs"],
                "where": "False",
                "equations": [
                    {"expression": "multi_dim_var >= no_dims"},
                    {"expression": "multi_dim_var >= multi_dim_expr"},
                ],
            },
        )
        assert valid_latex_backend.constraints["invalid_constr"].isnull().all()
        assert (
            "math_string" not in valid_latex_backend.constraints["invalid_constr"].attrs
        )

    @pytest.mark.parametrize(
        ("group", "definition"),
        [
            ("variables", {"bounds": {"min": 0, "max": 1}}),
            (
                "global_expressions",
                {"equations": [{"expression": "multi_dim_var + no_dims"}]},
            ),
            (
                "constraints",
                {"equations": [{"expression": "multi_dim_var >= no_dims"}]},
            ),
        ],
    )
    def test_add_component_not_valid_include_all(
        self, dummy_latex_backend_model, group, definition
    ):
        """With `include="all"`, math is generated even if `where` is never valid."""
        name = f"invalid_{group}_include_all"
        adder = getattr(dummy_latex_backend_model, f"add_{group.removesuffix('s')}")
        adder(name, {"foreach": ["nodes", "techs"], "where": "False", **definition})
        math_string = dummy_latex_backend_model.math_strings[group][name]
        assert r"\forall{}" in math_string

    def test_add_constraint_one_not_valid(self, valid_latex_backend):
        valid_latex_backend.add_constraint(
            "valid_constr",
            {
                "foreach": ["nodes", "techs"],
                "where": "with_inf",
                "equations": [
                    {"expression": "multi_dim_var >= no_dims"},
                    {"expression": "multi_dim_var >= multi_dim_expr", "where": "False"},
                ],
            },
        )
        assert (
            "multi_dim_expr"
            not in valid_latex_backend.math_strings["constraints"]["valid_constr"]
        )

    def test_add_objective(self, dummy_latex_backend_model):
        dummy_latex_backend_model.add_objective(
            "obj",
            {
                "equations": [{"expression": "sum(no_dim_var, over=[nodes, techs])"}],
                "sense": "minimize",
            },
        )
        assert dummy_latex_backend_model.objectives["obj"] == 1.0
        assert (
            "obj" not in dummy_latex_backend_model.math.parsing_components["expression"]
        )
        assert "obj" not in set().union(
            *dummy_latex_backend_model.math.parsing_components["where"].values()
        )

        assert len(dummy_latex_backend_model.objectives.data_vars) == 1

    @pytest.mark.parametrize(
        ("component_type", "dummy_def"),
        [
            ("global_expression", {"equations": []}),
            ("constraint", {"equations": []}),
            ("objective", {"equations": [], "sense": "minimize"}),
            ("variable", {"bounds": {"min": 0, "max": 1}, "domain": "real"}),
        ],
    )
    def test_skip_deactivated(
        self, caplog, dummy_latex_backend_model, component_type, dummy_def
    ):
        """Skip adding a component if it is deactivated in the math definition."""

        dummy_def["active"] = False
        with caplog.at_level(logging.DEBUG, logger="calliope.backend.backend_model"):
            getattr(dummy_latex_backend_model, f"add_{component_type}")(
                "foo", dummy_def
            )
        assert f"{component_type}s:foo | Component deactivated" in caplog.text
        assert "foo" not in dummy_latex_backend_model._dataset

    def test_skip_deactivated_postprocessed(self, caplog, dummy_latex_backend_model):
        """Skip adding a postprocessed expression if it is deactivated in the math definition."""

        dummy_def = {"active": False, "equations": []}
        with caplog.at_level(logging.DEBUG, logger="calliope.backend.backend_model"):
            da = dummy_latex_backend_model._add_postprocessed(
                "foo", dummy_def, dummy_latex_backend_model._dataset
            )
        assert "postprocessed:foo | Component deactivated" in caplog.text
        assert "foo" not in dummy_latex_backend_model._dataset
        assert da.equals(xr.DataArray())

    def test_default_objective_set(self, dummy_latex_backend_model):
        assert dummy_latex_backend_model.objective == "min_cost_optimisation"

    def test_new_objective_set(self, dummy_latex_backend_model):
        dummy_latex_backend_model.add_objective(
            "foo", {"equations": [{"expression": "no_dims"}], "sense": "minimise"}
        )
        dummy_latex_backend_model.set_objective("foo")
        assert dummy_latex_backend_model.objective == "foo"

    def test_new_objective_set_log(self, caplog, dummy_latex_backend_model):
        caplog.set_level(logging.INFO)
        dummy_latex_backend_model.set_objective("foo")
        assert ":foo | Objective activated." in caplog.text

    def test_add_piecewise_constraint(self, dummy_latex_backend_model):
        dummy_latex_backend_model.add_piecewise_constraint(
            "p_constr",
            {
                "foreach": ["nodes", "techs"],
                "where": "piecewise_x AND piecewise_y",
                "x_values": "piecewise_x",
                "x_expression": "multi_dim_var + 1",
                "y_values": "piecewise_y",
                "y_expression": "no_dim_var",
                "description": "FOO",
            },
        )
        math_string = dummy_latex_backend_model.math_strings["piecewise_constraints"][
            "p_constr"
        ]
        assert (
            r"\text{ breakpoint }\negthickspace \in \negthickspace\text{ breakpoints }"
            in math_string
        )
        assert (
            r"\text{if } \textbf{multi_dim_var}_\text{node,tech} + 1\mathord{=}\textit{piecewise_x}_\text{breakpoint}"
            in math_string
        )
        assert (
            r"\textbf{no_dim_var}\mathord{=}\textit{piecewise_y}_\text{breakpoint}"
            in math_string
        )

    def test_add_piecewise_constraint_no_foreach(self, dummy_latex_backend_model):
        dummy_latex_backend_model.add_piecewise_constraint(
            "p_constr_no_foreach",
            {
                "where": "piecewise_x AND piecewise_y",
                "x_values": "piecewise_x",
                "x_expression": "sum(multi_dim_var, over=[nodes, techs])",
                "y_values": "piecewise_y",
                "y_expression": "no_dim_var",
                "description": "BAR",
            },
        )
        math_string = dummy_latex_backend_model.math_strings["piecewise_constraints"][
            "p_constr_no_foreach"
        ]
        assert (
            r"\text{ breakpoint }\negthickspace \in \negthickspace\text{ breakpoints }"
            in math_string
        )

    @pytest.mark.parametrize(
        ("format", "expected"),
        [
            (
                "tex",
                textwrap.dedent(
                    r"""
                    \documentclass{article}

                    \usepackage{amsmath}
                    \usepackage[T1]{fontenc}
                    \usepackage{graphicx}
                    \usepackage[landscape, margin=2mm]{geometry}

                    \AtBeginDocument{ % escape underscores that are not in math
                        \catcode`_=12
                        \begingroup\lccode`~=`_
                        \lowercase{\endgroup\let~}\sb
                        \mathcode`_="8000
                    }

                    \begin{document}
                    \section{Where}

                    \paragraph{ expr }

                    foobar

                    \textbf{Uses}:
                    \begin{itemize}
                        \item no_dims
                    \end{itemize}

                    \textbf{Default}: 0

                    \begin{equation}
                    \resizebox{\ifdim\width>\linewidth0.95\linewidth\else\width\fi}{!}{$
                    \begin{array}{l}
                        \quad \textbf{expr} = \textit{no_dims} + 2\\
                    \end{array}
                    $}
                    \end{equation}
                    \section{Parameters}

                    \paragraph{ no_dims }

                    \textbf{Used in}:
                    \begin{itemize}
                        \item expr
                    \end{itemize}

                    \textbf{Default}: 0
                    \end{document}"""
                ),
            ),
            (
                "rst",
                textwrap.dedent(
                    r"""

                    Where
                    -----

                    expr
                    ^^^^

                    foobar

                    **Uses**:

                    * no_dims

                    **Default**: 0

                    .. container:: scrolling-wrapper

                        .. math::
                            \begin{array}{l}
                                \quad \textbf{expr} = \textit{no_dims} + 2\\
                            \end{array}

                    Parameters
                    ----------

                    no_dims
                    ^^^^^^^

                    **Used in**:

                    * expr

                    **Default**: 0
                    """
                ),
            ),
            (
                "md",
                textwrap.dedent(
                    r"""

                    ## Where

                    ### expr

                    foobar

                    **Uses**:

                    * [no_dims](#no_dims)

                    **Default**: 0

                    $$
                    \begin{array}{l}
                        \quad \textbf{expr} = \textit{no\_dims} + 2\\
                    \end{array}
                    $$

                    ## Parameters

                    ### no_dims

                    **Used in**:

                    * [expr](#expr)

                    **Default**: 0
                    """
                ),
            ),
        ],
    )
    def test_generate_math_doc(self, temp_dummy_latex_backend_model, format, expected):
        temp_dummy_latex_backend_model._load_inputs()
        temp_dummy_latex_backend_model.add_global_expression(
            "expr",
            {
                "equations": [{"expression": "no_dims + 2"}],
                "description": "foobar",
                "default": 0,
            },
        )
        doc = temp_dummy_latex_backend_model.generate_math_doc(format=format)
        assert doc == expected

    def test_generate_math_doc_no_params(self, temp_dummy_latex_backend_model):
        temp_dummy_latex_backend_model.add_global_expression(
            "expr",
            {
                "equations": [{"expression": "1 + 2"}],
                "description": "foobar",
                "default": 0,
            },
        )
        doc = temp_dummy_latex_backend_model.generate_math_doc(format="md")
        assert doc == textwrap.dedent(
            r"""

                    ## Where

                    ### expr

                    foobar

                    **Default**: 0

                    $$
                    \begin{array}{l}
                        \quad \textbf{expr} = 1 + 2\\
                    \end{array}
                    $$
                    """
        )

    def test_generate_math_doc_mkdocs_features_tabs(
        self, temp_dummy_latex_backend_model
    ):
        temp_dummy_latex_backend_model.add_global_expression(
            "expr",
            {
                "equations": [{"expression": "1 + 2"}],
                "description": "foobar",
                "default": 0,
            },
        )
        doc = temp_dummy_latex_backend_model.generate_math_doc(
            format="md", mkdocs_features=True
        )
        assert doc == textwrap.dedent(
            r"""

                    ## Where

                    ### expr

                    foobar

                    **Default**: 0

                    === "Math"

                        $$
                        \begin{array}{l}
                            \quad \textbf{expr} = 1 + 2\\
                        \end{array}
                        $$

                    === "YAML"

                        ```yaml
                        description: foobar
                        equations:
                        - expression: 1 + 2
                        default: 0
                        ```
                    """
        )

    def test_generate_math_doc_mkdocs_features_admonition(
        self, temp_dummy_latex_backend_model
    ):
        temp_dummy_latex_backend_model._load_inputs()
        temp_dummy_latex_backend_model.add_global_expression(
            "expr",
            {
                "equations": [{"expression": "no_dims + 1"}],
                "description": "foobar",
                "default": 0,
            },
        )
        doc = temp_dummy_latex_backend_model.generate_math_doc(
            format="md", mkdocs_features=True
        )
        assert doc == textwrap.dedent(
            r"""

                    ## Where

                    ### expr

                    foobar

                    ??? info "Uses"

                        * [no_dims](#no_dims)

                    **Default**: 0

                    === "Math"

                        $$
                        \begin{array}{l}
                            \quad \textbf{expr} = \textit{no\_dims} + 1\\
                        \end{array}
                        $$

                    === "YAML"

                        ```yaml
                        description: foobar
                        equations:
                        - expression: no_dims + 1
                        default: 0
                        ```

                    ## Parameters

                    ### no_dims

                    ??? info "Used in"

                        * [expr](#expr)

                    **Default**: 0
                    """
        )

    def test_generate_math_doc_mkdocs_features_not_in_md(
        self, temp_dummy_latex_backend_model
    ):
        with pytest.raises(exceptions.ModelError) as excinfo:
            temp_dummy_latex_backend_model.generate_math_doc(
                format="rst", mkdocs_features=True
            )

        assert check_error_or_warning(
            excinfo,
            "Cannot use MKDocs features when writing math to a non-Markdown file format.",
        )

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {"sense_string": r"\min{}"},
                textwrap.dedent(
                    r"""
                \begin{array}{l}
                    \min{}\!\!:\\[2em]
                \end{array}"""
                ),
            ),
            (
                {"where_string": r"foo \land bar"},
                textwrap.dedent(
                    r"""
                \begin{array}{l}
                    \text{if } foo \land bar\!\!:\\[2em]
                \end{array}"""
                ),
            ),
            (
                {"where_string": r""},
                textwrap.dedent(
                    r"""
                \begin{array}{l}
                \end{array}"""
                ),
            ),
            (
                {
                    "equation_strings": [
                        {"expression": "foo", "where": "bar"},
                        {"expression": "foo + 1", "where": ""},
                    ]
                },
                textwrap.dedent(
                    r"""
                \begin{array}{l}
                    \quad \text{if } bar\!\!:\\
                    \qquad foo\\[2em]
                    \quad foo + 1\\
                \end{array}"""
                ),
            ),
        ],
    )
    def test_generate_math_string(self, dummy_latex_backend_model, kwargs, expected):
        da = xr.DataArray(True, attrs=kwargs)
        dummy_latex_backend_model._generate_math_string("foo", "bar", da)
        assert dummy_latex_backend_model.math_strings["foo"]["bar"] == expected

    @pytest.mark.parametrize(
        ("instring", "kwargs", "expected"),
        [
            ("{{ foo }}", {"foo": 1}, "1"),
            ("{{ foo|iterator }}", {"foo": "techs"}, "tech"),
            ("{{ foo }} + {{ bar }}", {"foo": "1", "bar": "2"}, "1 + 2"),
            (
                "{{ foo|escape_underscores }}",
                {"foo": r"\text{foo_bar}_foo_{bar}"},
                r"\text{foo\_bar}_foo_{bar}",
            ),
            (
                "{{ foo|escape_underscores }}",
                {"foo": r"\textit{foo_bar}"},
                r"\textit{foo\_bar}",
            ),
            (
                "{{ foo|escape_underscores }}",
                {"foo": r"\textbf{foo_bar}"},
                r"\textbf{foo\_bar}",
            ),
            (
                "{{ foo|mathify_text_in_text }}",
                {"foo": r"\text{foo_bar} + \text{foo,\text{foo}_\textit{bar},bar}"},
                r"\text{foo_bar} + \text{foo,\(\text{foo}_\textit{bar}\),bar}",
            ),
        ],
    )
    def test_render(self, dummy_latex_backend_model, instring, kwargs, expected):
        rendered = dummy_latex_backend_model._render(instring, **kwargs)
        assert rendered == expected

    def test_get_variable_bounds_string(self, dummy_latex_backend_model):
        bounds = math_schema.Bounds.model_validate({"min": 1, "max": 2e6})
        refs = set()
        lb, ub = dummy_latex_backend_model._get_variable_bounds_string(
            "multi_dim_var", bounds, refs
        )
        assert lb == {"expression": r"1 \leq \textbf{multi_dim_var}_\text{node,tech}"}
        assert ub == {
            "expression": r"\textbf{multi_dim_var}_\text{node,tech} \leq 2\mathord{\times}10^{+06}"
        }
        assert refs == {"multi_dim_var"}

    def test_param_type(self, temp_dummy_latex_backend_model):
        temp_dummy_latex_backend_model._load_inputs()
        temp_dummy_latex_backend_model.add_global_expression(
            "expr",
            {
                "equations": [{"expression": "1 + with_inf"}],
                "description": "foobar",
                "default": 0,
            },
        )
        doc = temp_dummy_latex_backend_model.generate_math_doc(format="md")
        assert doc == textwrap.dedent(
            r"""

            ## Where

            ### expr

            foobar

            **Uses**:

            * [with_inf](#with_inf)

            **Default**: 0

            $$
            \begin{array}{l}
                \quad \textbf{expr} = 1 + \textit{with\_inf}_\text{node,tech}\\
            \end{array}
            $$

            ## Parameters

            ### with_inf

            With infinity values.

            **Used in**:

            * [expr](#expr)

            **Unit**: power

            **Default**: 100
            """
        )


class TestLatexBackendModelPostprocessed:
    MATH_STRINGS = {
        "post_expr1": r"""
            \begin{array}{l}
                \forall{}
                \text{ node }\negthickspace \in \negthickspace\text{ nodes, }
                \text{ tech }\negthickspace \in \negthickspace\text{ techs }
                \!\!:\\[2em]
                \quad (\textbf{test\_var}_\text{node,tech} \times 2) + \textit{no\_dims}\\
            \end{array}
            """,
        "post_expr2": r"""
            \begin{array}{l}
                \forall{}
                \text{ node }\negthickspace \in \negthickspace\text{ nodes, }
                \text{ tech }\negthickspace \in \negthickspace\text{ techs }
                \!\!,\\
                \text{if } (\textbf{test\_expr}_\text{node,tech}\mathord{>}\text{0} \lor \textbf{post\_expr1}_\text{node,tech} + \textbf{test\_var}_\text{node,tech}\mathord{<}\text{10})\!\!:\\[2em]
                \quad (\textbf{test\_var}_\text{node,tech} \times 2) + \textbf{test\_expr}_\text{node,tech}\\
            \end{array}
            """,
    }

    @pytest.fixture
    def processed_latex_backend_model(self, temp_dummy_latex_backend_model):
        temp_dummy_latex_backend_model._load_inputs()
        # Add a variable
        temp_dummy_latex_backend_model.add_variable(
            "test_var",
            {
                "foreach": ["nodes", "techs"],
                "where": "with_inf",
                "bounds": {"min": 0, "max": 1},
                "domain": "real",
            },
        )
        temp_dummy_latex_backend_model.add_global_expression(
            "test_expr",
            {
                "foreach": ["nodes", "techs"],
                "where": "with_inf",
                "equations": [{"expression": "test_var / with_inf"}],
            },
        )
        # Add a postprocessed expression
        temp_dummy_latex_backend_model._add_postprocessed(
            "post_expr1",
            {
                "foreach": ["nodes", "techs"],
                "equations": [{"expression": "test_var * 2 + no_dims"}],
                "description": "A postprocessed expression",
            },
            temp_dummy_latex_backend_model._dataset,
        )
        temp_dummy_latex_backend_model._add_postprocessed(
            "post_expr2",
            {
                "foreach": ["nodes", "techs"],
                "equations": [{"expression": "test_var * 2 + test_expr"}],
                "where": "test_expr > 0 OR post_expr1 + test_var < 10",
                "description": "A postprocessed expression with where clause",
                "default": 0,
            },
            temp_dummy_latex_backend_model._dataset,
        )

        return temp_dummy_latex_backend_model

    @pytest.mark.parametrize("name", ["post_expr1", "post_expr2"])
    def test_add_postprocessed(self, processed_latex_backend_model, name):
        """Test that postprocessed math entries are processed correctly by the latex backend."""

        # Verify the postprocessed expression was added
        assert name in processed_latex_backend_model.postprocessed
        assert (
            processed_latex_backend_model.postprocessed[name].attrs["math_repr"]
            == rf"\textbf{{{name}}}_\text{{node,tech}}"
        )

        # Verify the math string contains the expected expression
        math_string = processed_latex_backend_model.math_strings["postprocessed"][name]
        assert math_string.strip("\n") == textwrap.dedent(
            self.MATH_STRINGS[name]
        ).strip("\n").replace(r"\_", "_")

    def test_postprocessed_in_math_doc(self, processed_latex_backend_model):
        """Test that postprocessed expressions appear correctly in generated math documentation."""
        # Generate documentation and verify postprocessed section exists
        doc = processed_latex_backend_model.generate_math_doc(format="md")
        expected = textwrap.dedent(
            rf"""
            ## Postprocessed Statistics

            ### post_expr1

            A postprocessed expression

            **Used in**:

            * [post_expr2](#post_expr2)

            **Uses**:

            * [no_dims](#no_dims)
            * [test_var](#test_var)

            **Default**: nan

            $${self.MATH_STRINGS["post_expr1"]}$$

            ### post_expr2

            A postprocessed expression with where clause

            **Uses**:

            * [post_expr1](#post_expr1)
            * [test_expr](#test_expr)
            * [test_var](#test_var)

            **Default**: 0

            $${self.MATH_STRINGS["post_expr2"]}$$
        """
        )
        assert expected in doc
