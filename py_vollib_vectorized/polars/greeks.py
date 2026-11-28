from __future__ import annotations

import polars as pl

from ._utils import ModelFunction
from .typing import IntoExpr, Model


class Delta(ModelFunction):
    symbol = "pl_delta"
    output_name = "delta"


class Gamma(ModelFunction):
    symbol = "pl_gamma"
    output_name = "gamma"


class Theta(ModelFunction):
    symbol = "pl_theta"
    output_name = "theta"


class Rho(ModelFunction):
    symbol = "pl_rho"
    output_name = "rho"


class Vega(ModelFunction):
    symbol = "pl_vega"
    output_name = "vega"


def delta(flag: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr,
          q: IntoExpr | None = None, *, model: Model = "black_scholes", parallel: bool = False) -> pl.Expr:
    """
    Return the delta of a contract, as specified by the pricing model `model`.
    It is the central finite difference of the price for a move of 0.01 in the underlying price,
    or of 1% of the underlying price when that price is below 1, as in the pandas API of this package.
    Every argument but `model` and `parallel` is a column name, an expression or a number, and numbers are broadcast.

    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield. Required by, and only used with, the Black-Scholes-Merton model.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `delta`: the delta of each contract, null where an input is null.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.delta("flag", "S", "K", 0.2, 0.2, 0.2).round(6)).to_series().to_list()
    [0.467506, -0.136447]
    """
    return Delta.expression([flag, S, K, t, r, sigma], q, model, parallel)


def theta(flag: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr,
          q: IntoExpr | None = None, *, model: Model = "black_scholes", parallel: bool = False) -> pl.Expr:
    """
    Return the theta of a contract, as specified by the pricing model `model`.
    It is the change of the price when one day, 1/365 of a year, passes, or the change down to expiration
    when at most one day is left, which is 0 at expiration, as in the pandas API of this package.
    Every argument but `model` and `parallel` is a column name, an expression or a number, and numbers are broadcast.

    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield. Required by, and only used with, the Black-Scholes-Merton model.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `theta`: the theta of each contract, null where an input is null.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.theta("flag", "S", "K", 0.2, 0.2, 0.2).round(6)).to_series().to_list()
    [-0.0459, -0.005335]
    """
    return Theta.expression([flag, S, K, t, r, sigma], q, model, parallel)


def vega(flag: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr,
         q: IntoExpr | None = None, *, model: Model = "black_scholes", parallel: bool = False) -> pl.Expr:
    """
    Return the vega of a contract, as specified by the pricing model `model`.
    It is the change of the price for one volatility point (0.01): half the difference of the prices one point
    above and one point below `sigma`. A volatility below one point moves by 1/4096 of itself instead, and the
    difference is scaled to one point, as in the pandas API of this package.
    Every argument but `model` and `parallel` is a column name, an expression or a number, and numbers are broadcast.

    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield. Required by, and only used with, the Black-Scholes-Merton model.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `vega`: the vega of each contract, null where an input is null.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.vega("flag", "S", "K", 0.2, 0.2, 0.2).round(6)).to_series().to_list()
    [0.168926, 0.092838]
    """
    return Vega.expression([flag, S, K, t, r, sigma], q, model, parallel)


def rho(flag: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr,
        q: IntoExpr | None = None, *, model: Model = "black_scholes", parallel: bool = False) -> pl.Expr:
    """
    Return the rho of a contract, as specified by the pricing model `model`.
    Every argument but `model` and `parallel` is a column name, an expression or a number, and numbers are broadcast.

    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield. Required by, and only used with, the Black-Scholes-Merton model.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `rho`: the rho of each contract, null where an input is null.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.rho("flag", "S", "K", 0.2, 0.2, 0.2).round(6)).to_series().to_list()
    [0.083035, -0.027151]
    """
    return Rho.expression([flag, S, K, t, r, sigma], q, model, parallel)


def gamma(flag: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr,
          q: IntoExpr | None = None, *, model: Model = "black_scholes", parallel: bool = False) -> pl.Expr:
    """
    Return the gamma of a contract, as specified by the pricing model `model`.
    It is the second central finite difference of the price for a move of 0.01 in the underlying price,
    or of 1% of the underlying price when that price is below 1, as in the pandas API of this package.
    Every argument but `model` and `parallel` is a column name, an expression or a number, and numbers are broadcast.

    :param flag: For each contract, `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or 1 and -1. A string is a column name: use `pl.lit("c")` for a constant flag.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield. Required by, and only used with, the Black-Scholes-Merton model.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param parallel: Whether the expression itself splits the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks, and in `group_by` and `over`. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: A Float64 expression named `gamma`: the gamma of each contract, null where an input is null.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.gamma("flag", "S", "K", 0.2, 0.2, 0.2).round(6)).to_series().to_list()
    [0.046795, 0.025739]
    """
    return Gamma.expression([flag, S, K, t, r, sigma], q, model, parallel)
