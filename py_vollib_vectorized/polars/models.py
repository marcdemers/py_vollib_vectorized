from __future__ import annotations

import polars as pl

from ._utils import PluginFunction
from .typing import IntoExpr


class Black(PluginFunction):
    symbol = "pl_black"
    output_name = "Price"


class BlackScholes(PluginFunction):
    symbol = "pl_black_scholes"
    output_name = "Price"


class BlackScholesMerton(PluginFunction):
    symbol = "pl_black_scholes_merton"
    output_name = "Price"


def black(flag: IntoExpr, F: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr, *,
          parallel: bool = False) -> pl.Expr:
    """
    Price a Future option using the Black model.
    The price is discounted at the rate `r`, as in `vollib.black.black`.
    Every argument is a column name, an expression or a number, and numbers are broadcast.

    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param F: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility (as a decimal, i.e. 0.10 for 10%).
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `Price`: the price of each contract, null where an input is null.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "F": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.black("flag", "F", "K", 0.2, 0.2, 0.2).round(6)).to_series().to_list()
    [1.473929, 1.329821]
    """
    return Black.pl_plugin([flag, F, K, t, r, sigma], parallel=parallel)


def black_scholes(flag: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr, *,
                  parallel: bool = False) -> pl.Expr:
    """
    Price an option using the Black-Scholes model.
    Every argument is a column name, an expression or a number, and numbers are broadcast.

    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param S: The underlying asset price.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The interest free rate.
    :param sigma: The Implied Volatility (as a decimal, i.e. 0.10 for 10%).
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `Price`: the price of each contract, null where an input is null.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.black_scholes("flag", "S", "K", 0.2, 0.2, 0.2).round(6)).to_series().to_list()
    [2.895588, 0.611094]
    """
    return BlackScholes.pl_plugin([flag, S, K, t, r, sigma], parallel=parallel)


def black_scholes_merton(flag: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr,
                         q: IntoExpr, *, parallel: bool = False) -> pl.Expr:
    """
    Price an option using the Black-Scholes-Merton model.
    Every argument is a column name, an expression or a number, and numbers are broadcast.

    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param S: The underlying asset price.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The interest free rate.
    :param sigma: The Implied Volatility (as a decimal, i.e. 0.10 for 10%).
    :param q: The annualized continuous dividend yield.
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `Price`: the price of each contract, null where an input is null.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 99.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.black_scholes_merton("flag", "S", "K", 0.2, 0.2, 0.2, 0.0).round(6)).to_series().to_list()
    [2.895588, 0.235363]
    """
    return BlackScholesMerton.pl_plugin([flag, S, K, t, r, sigma, q], parallel=parallel)
