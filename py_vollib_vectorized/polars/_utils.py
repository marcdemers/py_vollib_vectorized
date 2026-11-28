"""Not meant for outside use."""
from __future__ import annotations

from pathlib import Path

import polars as pl
from polars.plugins import register_plugin_function

from .._model_calls import PricingModel


class PluginFunction:
    """
    One expression of the compiled plugin.
    Subclasses name the Rust function that computes it and the column it returns.
    """

    library = Path(__file__).parent.parent
    symbol = None
    output_name = None

    @staticmethod
    def to_expr(value):
        """A string is a column name, an expression is used as it is, and any other value is a literal."""
        if isinstance(value, pl.Expr):
            return value
        if isinstance(value, str):
            return pl.col(value)
        return pl.lit(value)

    @classmethod
    def pl_plugin(cls, args, *, parallel, **kwargs):
        """
        Returns the expression for the arguments `args` of the Rust function, named `output_name`.
        The expression is elementwise, with or without `parallel`: Polars may call it for the rows of
        one chunk or one batch at a time, on several threads, and `parallel` splits the rows of each call.
        """
        return register_plugin_function(
            plugin_path=cls.library,
            function_name=cls.symbol,
            args=[cls.to_expr(arg) for arg in args],
            kwargs={**kwargs, "parallel": bool(parallel)},
            is_elementwise=True,
        ).alias(cls.output_name)


class ModelFunction(PluginFunction):
    """An expression that takes the pricing model as an argument."""

    @classmethod
    def expression(cls, args, q, model, parallel):
        """Returns the expression for the contract fields `args`, with the dividend yield `q` for Black-Scholes-Merton only."""
        if PricingModel.from_name(model) is PricingModel.BLACK_SCHOLES_MERTON:
            if q is None:
                raise ValueError("Must pass a `q` to black scholes merton model (annualized continuous dividend yield).")
            args = [*args, q]
        return cls.pl_plugin(args, model=model, parallel=parallel)
