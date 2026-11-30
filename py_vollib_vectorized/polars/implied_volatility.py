from __future__ import annotations

import polars as pl

from ._utils import ModelFunction
from .typing import IntoExpr, Model


class ImpliedVolatility(ModelFunction):
    symbol = "pl_implied_volatility"
    output_name = "IV"


def implied_volatility(price: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, flag: IntoExpr,
                       q: IntoExpr | None = None, *, model: Model = "black_scholes",
                       parallel: bool = False) -> pl.Expr:
    """
    An extremely fast, efficient and accurate Implied Volatility calculator for option/future contracts.
    Every argument but `model` and `parallel` is a column name, an expression or a number, and numbers are broadcast.
    There is no `on_error` argument: a price that has no implied volatility gives a null, and never an error or a warning.

    :param price: The price of the option. With the Black model, the discounted price, as `black` returns it.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param q: The annualized continuous dividend yield. Required by, and only used with, the Black-Scholes-Merton model.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `IV`: the implied volatility of each contract. It is null where there is none: for a price below the intrinsic value or above the maximum price of its contract, for a time to expiration, underlying price or strike that is not positive, and where an input is null or NaN. It is never NaN, which the pandas functions return for these contracts.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0], "price": [0.1, 0.1]})
    >>> iv = pvp.implied_volatility("price", "S", "K", 0.2, 0.2, "flag", 0.0, model="black_scholes_merton")
    >>> df.select(iv.round(6)).to_series().to_list()
    [0.026213, 0.125858]
    """
    return ImpliedVolatility.expression([price, S, K, t, r, flag], q, model, parallel)


def implied_volatility_black(price: IntoExpr, F: IntoExpr, K: IntoExpr, r: IntoExpr, t: IntoExpr, flag: IntoExpr, *,
                             parallel: bool = False) -> pl.Expr:
    """
    The Implied Volatility of option contracts on futures in the Black model.
    Every argument but `parallel` is a column name, an expression or a number, and numbers are broadcast.

    .. warning::
        The interest rate `r` comes **before** the time to expiration `t`: the arguments are `(price, F, K, r, t, flag)`.
        That is the order of `vollib.black.implied_volatility.implied_volatility` and of the pandas function `vectorized_implied_volatility_black`.
        `implied_volatility` and every other expression of this module take `t` before `r`.
        In the wrong order the two give a wrong implied volatility, and no error: pass them by keyword, as in the last example below.

    :param price: The discounted price of the option, as `black` returns it.
    :param F: The price of the underlying asset.
    :param K: The strike price.
    :param r: The Interest Free Rate. It comes before `t`.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `IV`: the implied volatility of each contract. It is null where there is none: for a price below the intrinsic value or above the maximum price of its contract, for a time to expiration, underlying price or strike that is not positive, and where an input is null or NaN. It is never NaN, which the pandas functions return for these contracts.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "F": [95.0, 95.0], "K": [100.0, 90.0], "price": [0.1, 0.1]})
    >>> df.select(pvp.implied_volatility_black("price", "F", "K", 0.2, 0.2, "flag").round(6)).to_series().to_list()
    [0.077581, 0.081777]
    >>> by_keyword = pvp.implied_volatility_black("price", "F", "K", r=0.05, t=0.5, flag="flag")
    >>> df.select(by_keyword.round(6)).to_series().to_list()
    [0.048898, 0.051543]
    """
    return implied_volatility(price, F, K, t, r, flag, model="black", parallel=parallel)
