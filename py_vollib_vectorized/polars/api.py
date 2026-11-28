from __future__ import annotations

import warnings

import polars as pl

from .._model_calls import PricingModel
from ._utils import ModelFunction
from .greeks import Delta, Gamma, Rho, Theta, Vega
from .implied_volatility import ImpliedVolatility, implied_volatility
from .models import black, black_scholes, black_scholes_merton
from .typing import IntoExpr, Model


class AllGreeks(ModelFunction):
    symbol = "pl_all_greeks"
    output_name = "greeks"
    fields = tuple(greek.output_name for greek in (Delta, Gamma, Theta, Rho, Vega))
    temporary_name = "__py_vollib_vectorized_greeks__"
    temporary_volatility_name = "__py_vollib_vectorized_implied_volatility__"


def all_greeks(flag: IntoExpr, S: IntoExpr, K: IntoExpr, t: IntoExpr, r: IntoExpr, sigma: IntoExpr,
               q: IntoExpr | None = None, *, model: Model = "black_scholes", parallel: bool = False) -> pl.Expr:
    """
    Return all the greeks of a contract in one Struct column, as specified by the pricing model `model`.
    The values are those of `delta`, `gamma`, `theta`, `rho` and `vega`.
    They are computed together from eight option prices per contract, where the five functions compute eleven.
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
    :return: A Struct expression named `greeks` with the Float64 fields `delta`, `gamma`, `theta`, `rho` and `vega`, null where an input is null. `unnest` turns the fields into columns.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> greeks = df.select(pvp.all_greeks("flag", "S", "K", 0.2, 0.2, 0.2)).unnest("greeks")
    >>> greeks.select(pl.all().round(6)).to_dicts()
    [{'delta': 0.467506, 'gamma': 0.046795, 'theta': -0.0459, 'rho': 0.083035, 'vega': 0.168926}, {'delta': -0.136447, 'gamma': 0.025739, 'theta': -0.005335, 'rho': -0.027151, 'vega': 0.092838}]
    """
    return AllGreeks.expression([flag, S, K, t, r, sigma], q, model, parallel)


def price_dataframe(df: pl.DataFrame | pl.LazyFrame, *, flag_col: IntoExpr | None = None,
                    underlying_price_col: IntoExpr | None = None, strike_col: IntoExpr | None = None,
                    annualized_tte_col: IntoExpr | None = None, riskfree_rate_col: IntoExpr | None = None,
                    sigma_col: IntoExpr | None = None, price_col: IntoExpr | None = None,
                    dividend_col: IntoExpr | None = None, model: Model = "black_scholes",
                    parallel: bool = False) -> pl.DataFrame | pl.LazyFrame:
    """
    Utility function to price a Polars frame of option contracts by specifying the columns corresponding to each value.
    This function automatically calculates option price, option implied volatility and greeks in one call.
    Specifying a `sigma_col` will add the option prices and greeks.
    Specifying a `price_col` will add implied volatilities and greeks.
    Specifying both will add only greeks.
    A price that has no implied volatility gives a null implied volatility and null greeks, where the pandas `price_dataframe` gives NaN (and the delta and the gamma of a contract at expiration).
    The columns are added to the frame, where the pandas `price_dataframe` returns them on their own by default.
    A column of the frame that has the name of an added column is replaced, after every value is computed from the columns of `df`.

    :param df: Input DataFrame or LazyFrame.
    :param flag_col: Column containing the flags ('c' or 'call' for calls, 'p' or 'put' for puts, in any letter case, or 1 and -1).
    :param underlying_price_col: Column containing the price of the underlying.
    :param strike_col: Column containing the strike price.
    :param annualized_tte_col: Column containing the annualized time to expiration.
    :param riskfree_rate_col: Column containing the risk-free rate.
    :param sigma_col: Column containing the implied volatility (if unspecified, will be calculated).
    :param price_col: Column containing the price of the option (if unspecified, will be calculated).
    :param dividend_col: Column containing the annualized continuous dividend yield (only for Black-Scholes-Merton).
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param parallel: Whether the expressions themselves split the contracts of each call over every core. Set it on the in-memory engine for a frame in one or a few chunks. It is not needed for a frame in many chunks or with the streaming engine, where Polars uses every core already.
    :return: The frame, of the type of `df`, with the column `Price` or `IV` (or neither) and the columns `delta`, `gamma`, `theta`, `rho` and `vega` added. A LazyFrame stays lazy.

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"Flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0], "T": [0.2, 0.2], "R": [0.2, 0.2], "IV": [0.2, 0.2]})
    >>> priced = pvp.price_dataframe(df, flag_col="Flag", underlying_price_col="S", strike_col="K", annualized_tte_col="T", riskfree_rate_col="R", sigma_col="IV", model="black_scholes")
    >>> priced.columns
    ['Flag', 'S', 'K', 'T', 'R', 'IV', 'Price', 'delta', 'gamma', 'theta', 'rho', 'vega']
    >>> priced.select(pl.col("Price", "delta", "gamma").round(6)).to_dicts()
    [{'Price': 2.895588, 'delta': 0.467506, 'gamma': 0.046795}, {'Price': 0.611094, 'delta': -0.136447, 'gamma': 0.025739}]
    """
    if not isinstance(df, (pl.DataFrame, pl.LazyFrame)):
        raise TypeError(
            f"`df` must be a polars DataFrame or LazyFrame, got {type(df).__name__}. "
            "Use `py_vollib_vectorized.price_dataframe` for a pandas DataFrame.")
    required = {"flag_col": flag_col, "underlying_price_col": underlying_price_col, "strike_col": strike_col,
                "annualized_tte_col": annualized_tte_col, "riskfree_rate_col": riskfree_rate_col}
    for name, column in required.items():
        if column is None:
            raise ValueError(f"You must specify a `{name}` argument!")
    if price_col is None and sigma_col is None:
        raise ValueError("You must specify either `sigma_col`, `price_col`, or both!")
    pricing_model = PricingModel.from_name(model)
    if pricing_model is PricingModel.BLACK_SCHOLES_MERTON and dividend_col is None:
        raise ValueError("You must specify a `dividend_col` value with `black_scholes_merton` model.")
    if price_col is not None and sigma_col is not None:
        warnings.warn(
            "Both `price_col` and `sigma_col` were specified. If these two calculations were not calculated using the same "
            "library, this may lead to inconsistencies.",
            stacklevel=2)

    flag, S, K, t, r = required.values()
    sigma = sigma_col
    values = []
    temporaries = [AllGreeks.temporary_name]
    if price_col is None:
        if pricing_model is PricingModel.BLACK:
            values.append(black(flag, S, K, t, r, sigma, parallel=parallel))
        elif pricing_model is PricingModel.BLACK_SCHOLES:
            values.append(black_scholes(flag, S, K, t, r, sigma, parallel=parallel))
        else:
            values.append(black_scholes_merton(flag, S, K, t, r, sigma, dividend_col, parallel=parallel))
    elif sigma_col is None:
        sigma = AllGreeks.temporary_volatility_name
        volatility = implied_volatility(price_col, S, K, t, r, flag, dividend_col, model=model, parallel=parallel)
        df = df.with_columns(volatility.alias(sigma))
        values.append(pl.col(sigma).alias(ImpliedVolatility.output_name))
        temporaries.append(sigma)
    greeks = all_greeks(flag, S, K, t, r, sigma, dividend_col, model=model, parallel=parallel)
    df = df.with_columns(greeks.alias(AllGreeks.temporary_name))
    values.extend(pl.col(AllGreeks.temporary_name).struct.field(name) for name in AllGreeks.fields)
    return df.with_columns(values).drop(temporaries)
