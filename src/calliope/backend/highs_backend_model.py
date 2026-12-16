# Copyright (C) since 2013 Calliope contributors listed in AUTHORS.
# Licensed under the Apache 2.0 License (see LICENSE file).
"""Highs backend functionality."""

from __future__ import annotations

import bisect
import importlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Literal, SupportsFloat, overload

import numpy as np
import pandas as pd
import xarray as xr

from calliope.backend import backend_model
from calliope.backend.backend_model import ALL_COMPONENTS_T
from calliope.exceptions import BackendError, BackendWarning
from calliope.exceptions import warn as model_warn
from calliope.schemas import config_schema, math_schema

if importlib.util.find_spec("highspy") is not None:
    import highspy

LOGGER = logging.getLogger(__name__)


@dataclass
class HighsPiecewiseConstraint:
    """Indices of the auxiliary HiGHS rows and columns for one PWL constraint."""

    rows: list[int]
    columns: list[int]


class HighsBackendModel(backend_model.BackendModel):
    """highspy-specific backend functionality."""

    # Fallbacks so the class can be inspected without `highspy` installed;
    # replaced by the real highspy enums when the package is available.
    OBJECTIVE_SENSE_DICT = {
        "minimize": 1,
        "minimise": 1,
        "maximize": -1,
        "maximise": -1,
    }
    VARIABLE_DOMAIN_DICT = {"real": "continuous", "integer": "integer"}
    if importlib.util.find_spec("highspy") is not None:
        OBJECTIVE_SENSE_DICT = {
            "minimize": highspy.ObjSense.kMinimize,
            "minimise": highspy.ObjSense.kMinimize,
            "maximize": highspy.ObjSense.kMaximize,
            "maximise": highspy.ObjSense.kMaximize,
        }
        VARIABLE_DOMAIN_DICT = {
            "real": highspy.HighsVarType.kContinuous,
            "integer": highspy.HighsVarType.kInteger,
        }

    def __init__(
        self,
        inputs: xr.Dataset,
        math: math_schema.CalliopeBuildMath,
        build_config: config_schema.Build,
    ) -> None:
        """Highs solver interface class.

        Args:
            inputs (xr.Dataset): Calliope model data.
            math (math_schema.CalliopeBuildMath): Calliope math.
            build_config (config_schema.Build): Build configuration options.
        """
        if importlib.util.find_spec("highspy") is None:
            raise ImportError(
                "Install the `highspy` package to build the optimisation problem with the HiGHS backend."
            )
        super().__init__(inputs, math, build_config, highspy.Highs())
        self._instance: highspy.Highs
        self._set_instance_options()
        self.shadow_prices = HighsShadowPrices(self)

    def _set_instance_options(self) -> None:
        """Set non-default HiGHS options that must hold whenever the model is (re)built.

        HiGHS silently drops matrix coefficients with an absolute value below
        `small_matrix_value` (default 1e-9) and `highspy>=1.15` raises an exception on
        the resulting warning status, so we lower the tolerance to its allowed minimum.
        Must be re-applied after any `resetOptions` call.
        """
        self._instance.setOptionValue("small_matrix_value", 1e-12)

    def _add_variable(  # noqa: D102, override
        self,
        name: str,
        where: xr.DataArray,
        references: set,
        domain_type: str,
        bounds: math_schema.Bounds,
    ) -> xr.DataArray:
        lb = self._get_variable_bound(bounds.min, name, references)
        ub = self._get_variable_bound(bounds.max, name, references)
        template, mask, (lb_vals, ub_vals) = self._broadcast_to_mask(where, lb, ub)

        # Adding all variables in one batch is much faster in HiGHS than one at a time
        # Variables get bounds here, but no objective or constraint coefficients
        n_new = int(mask.sum())
        first_col = self._instance.getNumCol()
        status = self._instance.addCols(
            n_new,
            np.zeros(n_new),  # objective coefficients
            np.asarray(lb_vals[mask], dtype=float),  # lower bounds
            np.asarray(ub_vals[mask], dtype=float),  # upper bounds
            0,  # number of constraint matrix entries
            np.zeros(n_new, dtype=np.int32),  # matrix column starts
            np.empty(0, dtype=np.int32),  # matrix row indices
            np.empty(0),  # matrix values
        )
        if status != highspy.HighsStatus.kOk:
            raise BackendError(
                f"Failed to add variable `{name}` to the HiGHS model (status: {status})."
            )
        cols = np.arange(first_col, first_col + n_new, dtype=np.int32)
        if domain_type != self.VARIABLE_DOMAIN_DICT["real"]:
            # Integer/binary domains have to be set separately after a batch add
            self._instance.changeColsIntegrality(
                n_new, cols, np.full(n_new, int(domain_type), dtype=np.uint8)
            )

        variables = [
            highspy.highs.highs_var(col, self._instance) for col in cols.tolist()
        ]
        return self._scatter_objects(template, mask, variables)

    def _add_global_expression(  # noqa: D102, override
        self, name: str, where: xr.DataArray, expression: xr.DataArray
    ) -> xr.DataArray:
        expression = expression.squeeze(drop=True)
        self._clean_arrays(expression)
        to_fill = expression.where(where)

        return to_fill

    @staticmethod
    def _to_csr(
        lengths: np.ndarray, idxs: list[list[int]], vals: list[list[float]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Flatten per-row column indices and coefficients into a HiGHS CSR matrix.

        Entries are sorted by (row, column) and duplicate columns within a row are
        summed (3x + 3x + 3y -> 6x + 3y). Otherwise, HiGHS would reject a row that
        references the same column twice.

        Args:
            lengths (np.ndarray): Number of entries in each row.
            idxs (list[list[int]]): Column indices of each row.
            vals (list[list[float]]): Coefficients of each row.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]:
                Row start offsets, column indices and coefficients.
        """
        n_elements = int(lengths.sum())
        rows = np.repeat(np.arange(lengths.size), lengths)
        cols = np.fromiter(chain.from_iterable(idxs), np.int32, n_elements)
        coefs = np.fromiter(chain.from_iterable(vals), np.float64, n_elements)

        order = np.lexsort((cols, rows))
        rows, cols, coefs = rows[order], cols[order], coefs[order]

        duplicate = np.zeros(n_elements, dtype=bool)
        duplicate[1:] = (cols[1:] == cols[:-1]) & (rows[1:] == rows[:-1])
        if duplicate.any():
            unique = ~duplicate
            coefs = np.add.reduceat(coefs, np.flatnonzero(unique))
            rows, cols = rows[unique], cols[unique]

        starts = np.searchsorted(rows, np.arange(lengths.size)).astype(np.int32)
        return starts, cols, coefs

    def _add_constraint(  # noqa: D102, override
        self, name: str, where: xr.DataArray, expression: xr.DataArray
    ) -> xr.DataArray:
        template, mask, (expr_vals,) = self._broadcast_to_mask(where, expression)
        exprs = expr_vals[mask]
        n_new = exprs.size

        lower = np.empty(n_new)
        upper = np.empty(n_new)
        lengths = np.empty(n_new, dtype=np.int64)
        idxs: list[list[int]] = []
        vals: list[list[float]] = []
        for idx, expr in enumerate(exprs):
            expr_bounds = getattr(expr, "bounds", None)
            if expr_bounds is None:
                raise BackendError(
                    f"Failed to add constraint `{name}` to the HiGHS model: "
                    "constraint bounds must be set via a comparison (>=, ==, <=)."
                )
            lower[idx], upper[idx] = expr_bounds
            idxs.append(expr.idxs)
            vals.append(expr.vals)
            lengths[idx] = len(expr.idxs)

        # Adding all constraints in one batch, as a compressed sparse row (CSR) matrix,
        # is much faster in HiGHS than one at a time
        starts, cols, coefs = self._to_csr(lengths, idxs, vals)
        first_row = self._instance.getNumRow()
        status = self._instance.addRows(
            n_new, lower, upper, coefs.size, starts, cols, coefs
        )
        if status != highspy.HighsStatus.kOk:
            raise BackendError(
                f"Failed to add constraint `{name}` to the HiGHS model (status: {status})."
            )

        constraints = [
            highspy.highs.highs_cons(row, self._instance)
            for row in range(first_row, first_row + n_new)
        ]
        return self._scatter_objects(template, mask, constraints)

    @staticmethod
    def _to_highs_objective(
        val: Any,
    ) -> highspy.highs.highs_linear_expression | highspy.highs.highs_var:
        """Coerce constant (numeric) objectives to expressions, as required by highspy."""
        if not isinstance(
            val, (highspy.highs.highs_linear_expression, highspy.highs.highs_var)
        ):
            val = highspy.highs.highs_linear_expression(float(val))
        return val

    def _add_objective(  # noqa: D102, override
        self, name: str, where: xr.DataArray, expression: xr.DataArray, sense: int
    ) -> xr.DataArray:
        if name == self.objective:
            self._instance.setObjective(
                obj=self._to_highs_objective(expression.item()), sense=sense
            )
            self.objective = name
            self.log("objectives", name, "Objective activated.")
        return expression

    def set_objective(self, name: str) -> None:  # noqa: D102, override
        to_set = self.objectives[name]
        sense = self.OBJECTIVE_SENSE_DICT[self.math.objectives[name].sense]
        self._instance.setObjective(
            obj=self._to_highs_objective(to_set.item()), sense=sense
        )
        self.objective = name
        self.log("objectives", name, "Objective activated.", level="info")

    def get_parameter(  # noqa: D102, override
        self, name: str, as_backend_objs: bool = True
    ) -> xr.DataArray:
        parameter = self.parameters.get(name, None)
        if parameter is None:
            raise KeyError(f"Unknown parameter: {name}")

        return parameter.astype(float)

    @overload
    def get_constraint(  # noqa: D102, override
        self, name: str, as_backend_objs: Literal[True] = True, eval_body: bool = False
    ) -> xr.DataArray: ...

    @overload
    def get_constraint(  # noqa: D102, override
        self, name: str, as_backend_objs: Literal[False], eval_body: bool = False
    ) -> xr.Dataset: ...

    def get_constraint(  # noqa: D102, override
        self, name: str, as_backend_objs: bool = True, eval_body: bool = False
    ) -> xr.DataArray | xr.Dataset:
        constraint = self.constraints.get(name, None)
        if constraint is None:
            raise KeyError(f"Unknown constraint: {name}")
        if isinstance(constraint, xr.DataArray) and not as_backend_objs:
            if eval_body:
                raise BackendError(
                    "Cannot return the evaluated body of a HiGHS constraint. "
                    "Set `eval_body=False` to return a string representation of the constraint instead."
                )
            return self._apply_func(
                self._cons_to_str, constraint.notnull(), 1, constraint
            )
        return constraint

    def get_variable(  # noqa: D102, override
        self, name: str, as_backend_objs: bool = True
    ) -> xr.DataArray:
        variable = self.variables.get(name, None)
        if variable is None:
            raise KeyError(f"Unknown variable: {name}")
        if not as_backend_objs and not variable.isnull().all():
            if self._instance.getSolution().value_valid:
                if not variable.dims:
                    da = xr.DataArray(self._instance.val(variable.item()))
                else:
                    df = pd.Series(
                        self._instance.vals(variable.to_series().dropna().to_dict())
                    ).reindex(variable.coords.to_index())
                    da = df.to_xarray()
                variable = da.rename(variable.name).assign_attrs(variable.attrs)
            else:
                # Without a valid solution, HiGHS returns all-zero variable values,
                # so we fall back to string representations (as the pyomo backend does).
                variable = self._apply_func(
                    self._expr_to_str, variable.notnull(), 1, variable
                )
        return variable

    def get_variable_bounds(self, name: str) -> xr.Dataset:  # noqa: D102, override
        variable = self.get_variable(name, as_backend_objs=True)

        lb, ub = self._apply_func(
            self._from_highs_variable_bounds, variable.notnull(), 2, variable
        )
        return xr.Dataset({"lb": lb, "ub": ub}, attrs=variable.attrs)

    def _get_expression(  # noqa: D102, override
        self,
        name: str,
        as_backend_objs,
        eval_body,
        component_type: Literal["global_expressions", "objectives"],
    ) -> xr.DataArray:
        expression = getattr(self, component_type).get(name, None)
        if expression is None:
            raise KeyError(f"Unknown {component_type.removesuffix('s')}: {name}")
        if isinstance(expression, xr.DataArray) and not as_backend_objs:
            if not eval_body or not self._instance.getSolution().value_valid:
                return self._apply_func(
                    self._expr_to_str, expression.notnull(), 1, expression
                )
            else:
                return self._apply_func(
                    self._from_highs_expr,
                    expression.notnull(),
                    1,
                    expression,
                    col_values=self._instance.getSolution().col_value,
                )
        else:
            return expression

    def _solve(
        self, solve_config: config_schema.Solve, warmstart: bool = False
    ) -> xr.Dataset:
        self._instance.resetOptions()
        self._set_instance_options()
        if not warmstart:
            # HiGHS hot-starts automatically from the basis/solution of a previous
            # solve; clearing the solver state forces a cold start.
            self._instance.clearSolver()
        for k, v in solve_config.solver_options.items():
            self._instance.setOptionValue(k, v)

        if solve_config.save_logs is not None:
            logdir = Path(solve_config.save_logs)
            self._instance.setOptionValue("log_file", (logdir / "highs.log").as_posix())

        self._instance.solve()
        termination = self._instance.getModelStatus()
        if termination == highspy.HighsModelStatus.kOptimal:
            results = self.load_results(
                solve_config.postprocessing_active, solve_config.zero_threshold
            )
        else:
            model_warn("Model solution was non-optimal.", _class=BackendWarning)
            results = xr.Dataset()

        termination = self._instance.modelStatusToString(termination).lower()
        results.attrs["termination_condition"] = str(termination)
        return results

    def verbose_strings(self) -> None:  # noqa: D102, override
        def __renamer(val, *idx, name: str):
            new_obj_name = f"{name}[{'__'.join(idx)}]"
            val.name = new_obj_name

        attribute_names = ["variables", "constraints", "piecewise_constraints"]
        with self._datetime_as_string(self._dataset):
            for da in self._dataset.filter_by_attrs(coords_in_name=False).values():
                if da.attrs["obj_type"] not in attribute_names:
                    continue
                self._apply_func(
                    __renamer,
                    da.notnull(),
                    1,
                    da,
                    *[da.coords[i].str.replace(" ", "_") for i in da.dims],
                    name=da.name,
                )
                da.attrs["coords_in_name"] = True
        self._has_verbose_strings = True

    def to_lp(self, path: str | Path) -> None:  # noqa: D102, override
        if Path(path).suffix != ".lp":
            raise ValueError("File extension must be `.lp`")
        self._instance.writeModel(str(path))

    def delete_component(self, key: str, component_type: ALL_COMPONENTS_T) -> None:
        """Delete object from the backend model object linked to a component.

        Args:
            key (str): Name of object
            component_type (str): Object type
        """
        if key not in self._dataset or self._dataset[key].obj_type != component_type:
            return
        if component_type == "piecewise_constraints":
            pieces = [
                val
                for val in self._dataset[key].values.ravel()
                if isinstance(val, HighsPiecewiseConstraint)
            ]
            rows = sorted({i for piece in pieces for i in piece.rows})
            columns = sorted({i for piece in pieces for i in piece.columns})
            del self._dataset[key]
            if rows:
                self._instance.deleteRows(len(rows), np.asarray(rows, dtype=np.int32))
                self._shift_stale_indices(rows, "constraints")
            if columns:
                self._instance.deleteCols(
                    len(columns), np.asarray(columns, dtype=np.int32)
                )
                self._shift_stale_indices(columns, "variables")
        elif component_type in ("variables", "constraints"):
            deleted = self._collect_indices(self._dataset[key])
            del self._dataset[key]
            if deleted:
                sorted_deleted = sorted(deleted)
                arr = np.asarray(sorted_deleted, dtype=np.int32)
                if component_type == "variables":
                    self._instance.deleteCols(len(arr), arr)
                else:
                    self._instance.deleteRows(len(arr), arr)
                self._shift_stale_indices(sorted_deleted, component_type)
        else:
            del self._dataset[key]

    @staticmethod
    def _collect_indices(da: xr.DataArray) -> list[int]:
        """Gather the `.index` attribute of every non-null backend object in a DataArray."""
        indices: list[int] = []
        for val in da.values.ravel():
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            indices.append(int(val.index))
        return indices

    def _shift_stale_indices(
        self,
        sorted_deleted: list[int],
        component_type: Literal["variables", "constraints"],
    ) -> None:
        """Refresh `.index` on remaining backend objects after a batch delete.

        HiGHS shifts internal row/column indices on deleteRows/deleteCols, but
        the Python wrappers (`highs_var`, `highs_cons`, `highs_linear_expression`)
        hold copies of the old indices and must be corrected manually.
        """
        if not sorted_deleted:
            return

        if component_type == "variables":
            obj_targets = ("variables",)
            expr_targets = ("global_expressions", "objectives")
        else:
            obj_targets = ("constraints",)
            expr_targets = ()

        for da in self._dataset.data_vars.values():
            obj_type = da.attrs.get("obj_type")
            if obj_type == "piecewise_constraints":
                for val in da.values.ravel():
                    if not isinstance(val, HighsPiecewiseConstraint):
                        continue
                    indices = val.columns if component_type == "variables" else val.rows
                    indices[:] = [
                        i - bisect.bisect_left(sorted_deleted, i) for i in indices
                    ]
            elif obj_type in obj_targets:
                for val in da.values.ravel():
                    if val is None or (isinstance(val, float) and np.isnan(val)):
                        continue
                    val.index = val.index - bisect.bisect_left(
                        sorted_deleted, val.index
                    )
            elif obj_type in expr_targets:
                for val in da.values.ravel():
                    if not isinstance(val, highspy.highs.highs_linear_expression):
                        continue
                    val.idxs = [
                        i - bisect.bisect_left(sorted_deleted, i) for i in val.idxs
                    ]

    def update_input(  # noqa: D102, override
        self, name: str, new_values: xr.DataArray | SupportsFloat
    ) -> None:
        self._update_input(name, new_values, mutable=False)

    def update_variable_bounds(  # noqa: D102, override
        self,
        name: str,
        *,
        min: xr.DataArray | SupportsFloat | None = None,
        max: xr.DataArray | SupportsFloat | None = None,
    ) -> None:
        variable_da = self.get_variable(name)
        bound_das: dict = {}
        for bound_name, new_bounds in {"min": min, "max": max}.items():
            if new_bounds is None:
                self.log(
                    "variables",
                    name,
                    f"{bound_name} bound not being updated as it has not been defined.",
                )
                bound_das[bound_name] = xr.DataArray(np.nan)
                continue

            existing_bound_param = self.math.variables[name].bounds[bound_name]
            if existing_bound_param in self.parameters:
                raise BackendError(
                    "Cannot update variable bounds that have been set by parameters. "
                    f"Use `update_input('{existing_bound_param}')` to update the {bound_name} bound of {name}."
                )

            bound_das[bound_name] = xr.DataArray(new_bounds)
            missing_dims_in_new_vals = set(variable_da.dims).difference(
                bound_das[bound_name].dims
            )
            if missing_dims_in_new_vals:
                self.log(
                    "variables",
                    name,
                    f"New `{bound_name}` bounds will be broadcast along the {missing_dims_in_new_vals} dimension(s).",
                    "info",
                )

        self._apply_func(
            self._update_highs_variable,
            variable_da.notnull()
            & (bound_das["min"].notnull() | bound_das["max"].notnull()),
            1,
            variable_da,
            bound_das["min"],
            bound_das["max"],
        )

    def fix_variable(  # noqa: D102, override
        self, name: str, where: xr.DataArray | None = None
    ) -> None:
        if not self._instance.getSolution().value_valid:
            raise BackendError(
                "Cannot fix variable values without already having solved the model successfully."
            )

        variable_da = self.get_variable(name)
        if where is not None:
            variable_da = variable_da.where(where.fillna(0))

        self._apply_func(
            self._fix_highs_variable, variable_da.notnull(), 1, variable_da
        )

    def unfix_variable(  # noqa: D102, override
        self, name: str, where: xr.DataArray | None = None
    ) -> None:
        raise BackendError(
            "Cannot unfix a variable using the HiGHS backend; "
            "you will need to rebuild your backend or update variable bounds to match the original bounds."
        )

    @property
    def has_integer_or_binary_variables(self) -> bool:  # noqa: D102, override
        return any(
            self._instance.getColIntegrality(var.index)[1]
            == self.VARIABLE_DOMAIN_DICT["integer"]
            for var in self._instance.getVariables()
        )

    def _to_piecewise_constraint(  # noqa: D102, override
        self,
        x_var: highspy.highs.highs_var,
        y_var: highspy.highs.highs_var,
        *vals: float,
        name: str,
        n_breakpoints: int,
    ) -> HighsPiecewiseConstraint:
        if not isinstance(x_var, highspy.highs.highs_var) or not isinstance(
            y_var, highspy.highs.highs_var
        ):
            raise BackendError(
                "HiGHS backend can only build piecewise constraints using decision variables."
            )

        x = np.asarray(vals[:n_breakpoints], dtype=float)
        y = np.asarray(vals[n_breakpoints:], dtype=float)
        if x.size != y.size:
            raise BackendError("Arguments xpts and ypts must have the same length.")
        valid = ~(np.isnan(x) | np.isnan(y))
        if np.any(np.isnan(x) != np.isnan(y)):
            raise BackendError("Piecewise breakpoint values must be paired.")
        x, y = x[valid], y[valid]
        if x.size < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise BackendError(
                "Piecewise constraints require at least two finite breakpoints."
            )
        if np.any(np.diff(x) <= 0):
            raise BackendError("Piecewise x breakpoints must be strictly increasing.")

        # A convex combination on one selected segment represents arbitrary
        # (including nonconvex) PWL graphs over the breakpoint domain.
        columns = []
        weights = []
        segments = []
        rows = []
        for i in range(x.size):
            var = self._instance.addVariable(lb=0, ub=1, name=f"{name}_weight_{i}")
            weights.append(var)
            columns.append(var.index)
        for i in range(x.size - 1):
            var = self._instance.addVariable(
                lb=0,
                ub=1,
                type=highspy.HighsVarType.kInteger,
                name=f"{name}_segment_{i}",
            )
            segments.append(var)
            columns.append(var.index)

        def add_row(expr):
            rows.append(self._instance.addConstr(expr).index)

        add_row(sum(weights) == 1)
        add_row(sum(segments) == 1)
        add_row(x_var == sum(float(v) * w for v, w in zip(x, weights, strict=True)))
        add_row(y_var == sum(float(v) * w for v, w in zip(y, weights, strict=True)))
        for i, weight in enumerate(weights):
            adjacent = segments[max(0, i - 1) : min(len(segments), i + 1)]
            add_row(weight <= sum(adjacent))
        return HighsPiecewiseConstraint(rows=rows, columns=columns)

    def _update_highs_variable(
        self, orig: highspy.highs.highs_var, lower_bound: float, upper_bound: float
    ) -> None:
        """Utility function to update highs variable bounds in-place.

        Args:
            orig (highspy.highs.highs_var): Highs variable to update.
            lower_bound (float): New variable lower bound.
            upper_bound (float): New variable upper bound.
        """
        orig_lb, orig_ub = self._from_highs_variable_bounds(orig)
        lower_bound = orig_lb if pd.isna(lower_bound) else lower_bound
        upper_bound = orig_ub if pd.isna(upper_bound) else upper_bound
        self._instance.changeColBounds(orig.index, lower_bound, upper_bound)

    def _fix_highs_variable(self, orig: highspy.highs.highs_var) -> None:
        """Utility function to fix a Highs variable to its value in the optimisation model solution.

        Fixed variables will be considered as parameters in the subsequent solve.

        Args:
            orig (highspy.highs.highs_var): Highs variable to fix.

        Raises:
            BackendError: Can only fix variables if they have values assigned to them from an optimal solution.
        """
        bound = self._from_highs_var(orig)
        self._update_highs_variable(orig, bound, bound)  # type: ignore

    def _from_highs_variable_bounds(
        self, val: highspy.highs.highs_var
    ) -> tuple[float, float]:
        """Evaluate Highs decision variable object bounds.

        Args:
            val (highspy.highs.highs_var): Variable object to be evaluated.

        Returns:
            tuple[float, float]: Variable lower and upper bound.
        """
        _, _, lb, ub, _ = self._instance.getCol(val.index)
        return lb, ub

    def _from_highs_var(self, val: highspy.highs.highs_var) -> Any:
        """Evaluate Highs variable object.

        Args:
            val (highspy.LinExpr): expression object to be evaluated

        Returns:
            Any: If the input is nullable, return np.nan, otherwise a numeric value
            (eval_body=True and problem is optimised) or a string.
        """
        return self._instance.variableValue(val.index)

    def _from_highs_expr(
        self,
        val: highspy.LinExpr | highspy.highs.highs_var | float,
        *,
        col_values: list,
    ) -> int | float | None:
        """Evaluate Highs object in an expression array.

        Args:
            val (highspy.LinExpr | highspy.highs.highs_var | float): object to be evaluated; could be an expression, decision variable, or simple number stored in the global expression array.
            col_values (list): List of column values for variable evaluation.

        Returns:
            (int | float | None): the evaluated result.
        """
        if isinstance(val, highspy.highs.highs_linear_expression):
            return val.evaluate(col_values)
        elif isinstance(val, highspy.highs.highs_var):
            return self._instance.variableValue(val.index)
        elif isinstance(val, int | float):
            return val
        else:
            raise TypeError(
                f"Cannot convert highs object of type {type(val)} to a numeric value."
            )

    def _col_name(self, idx: int) -> str:
        """Return the variable name for a column index, or a generic fallback."""
        status, name = self._instance.getColName(int(idx))
        if status != highspy.HighsStatus.kOk or not name:
            return f"_v{int(idx)}"
        return name

    def _linexpr_to_str(self, expr: highspy.highs.highs_linear_expression) -> str:
        """Render a `highs_linear_expression` using variable names instead of column indices.

        The native `__str__` emits placeholders like `2.0_v0` regardless of whether
        column names have been set, which makes debug output and the
        `as_backend_objs=False` API surface useless for inspecting models.
        """
        parts: list[str] = []
        for idx, coef in zip(expr.idxs, expr.vals):
            name = self._col_name(idx)
            if coef == 1:
                parts.append(f"+ {name}")
            elif coef == -1:
                parts.append(f"- {name}")
            elif coef >= 0:
                parts.append(f"+ {coef:g}*{name}")
            else:
                parts.append(f"- {abs(coef):g}*{name}")
        if expr.constant:
            const = expr.constant
            if const >= 0:
                parts.append(f"+ {const:g}")
            else:
                parts.append(f"- {abs(const):g}")
        body = " ".join(parts).lstrip("+ ").strip()
        if not body:
            body = "0"
        return body

    def _expr_to_str(
        self,
        val: highspy.highs.highs_linear_expression | highspy.highs.highs_var | float,
    ) -> str:
        """Programmatic string repr for the values stored in expression/objective DataArrays."""
        if isinstance(val, highspy.highs.highs_linear_expression):
            return self._linexpr_to_str(val)
        if isinstance(val, highspy.highs.highs_var):
            return self._col_name(val.index)
        return str(val)

    def _cons_to_str(self, cons: highspy.highs.highs_cons) -> str:
        """Programmatic string repr for a `highs_cons`, using variable names and bounds."""
        expr = cons.expr()
        body = self._linexpr_to_str(expr)
        lb, ub = expr.bounds if expr.bounds is not None else (-np.inf, np.inf)
        if lb == ub:
            return f"{body} == {lb:g}"
        if np.isneginf(lb):
            return f"{body} <= {ub:g}"
        if np.isposinf(ub):
            return f"{body} >= {lb:g}"
        return f"{lb:g} <= {body} <= {ub:g}"


class HighsShadowPrices(backend_model.ShadowPrices):
    """Highs shadow price functionality."""

    def __init__(self, backend_obj: HighsBackendModel):
        """Create highspy shadow price functions."""
        self._backend_obj = backend_obj

    def get(self, name: str) -> xr.DataArray:  # noqa: D102, override
        constraint = self._backend_obj.get_constraint(name, as_backend_objs=True)
        solution = self._backend_obj._instance.getSolution()
        if not solution.dual_valid:
            # E.g. MILP solutions: HiGHS returns all-zero (invalid) duals rather
            # than raising, so we have to check validity explicitly.
            return xr.full_like(constraint, np.nan, dtype=float)
        # Fetch all duals once rather than per constraint element
        row_dual = np.asarray(solution.row_dual)
        return self._backend_obj._apply_func(
            lambda cons: row_dual[cons.index], constraint.notnull(), 1, constraint
        )

    def activate(self):
        """No-op: HiGHS always computes duals; they cannot be turned on or off."""
        pass

    def deactivate(self):
        """No-op: HiGHS always computes duals; they cannot be turned on or off."""
        pass

    @property
    def is_active(self) -> bool:
        """Always True, since HiGHS duals cannot be turned off."""
        return True

    @property
    def available_constraints(self) -> Iterable:  # noqa: D102, override
        return self._backend_obj.constraints.data_vars
