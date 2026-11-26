"""The types of the arguments of the expression functions."""
from __future__ import annotations

from typing import Literal, TypeAlias, Union

import polars as pl

Model: TypeAlias = Literal["black", "black_scholes", "black_scholes_merton"]
IntoExpr: TypeAlias = Union[str, pl.Expr, pl.Series, float, int]
