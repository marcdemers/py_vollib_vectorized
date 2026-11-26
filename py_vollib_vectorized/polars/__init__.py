"""
Polars expressions for option prices, implied volatilities and greeks.

The functions take column names, expressions or numbers and return a :obj:`polars.Expr`, which Polars
evaluates in a compiled plugin, on DataFrames and LazyFrames, on the in-memory and the streaming engine.
They return the numbers of the pandas functions of `py_vollib_vectorized`.

>>> import polars as pl
>>> import py_vollib_vectorized.polars as pvp
>>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0], "t": [0.2, 0.2]})
>>> df.with_columns(pvp.black_scholes("flag", "S", "K", "t", 0.2, 0.2).round(6)).to_dicts()
[{'flag': 'c', 'S': 95.0, 'K': 100.0, 't': 0.2, 'Price': 2.895588}, {'flag': 'p', 'S': 95.0, 'K': 90.0, 't': 0.2, 'Price': 0.611094}]
"""
try:
    import polars  # noqa: F401
except ImportError as error:
    raise ImportError(
        "`py_vollib_vectorized.polars` requires Polars. "
        "Install it with `pip install \"py_vollib_vectorized[polars]\"`.") from error

from .api import all_greeks, price_dataframe
from .greeks import delta, gamma, rho, theta, vega
from .implied_volatility import implied_volatility, implied_volatility_black
from .models import black, black_scholes, black_scholes_merton

__all__ = [
    'black',
    'black_scholes',
    'black_scholes_merton',
    'implied_volatility',
    'implied_volatility_black',
    'delta',
    'gamma',
    'theta',
    'rho',
    'vega',
    'all_greeks',
    'price_dataframe',
]
