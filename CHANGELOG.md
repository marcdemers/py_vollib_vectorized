# Changelog

## Unreleased

### Fixed

- The implied volatility functions no longer report the value of a contract without time value as a price above its maximum.
  With an underlying price or a strike that is not positive, the intrinsic value of a contract is also its maximum price: 0 for a call on an underlying at 0 or a put struck at 0, the underlying price for a call struck at 0.
  That price warned "Found Above Maximum Price contracts", and `on_error="raise"` raised `PriceIsAboveMaximum` for the whole call.
  The contract has no implied volatility and stays NaN, now without a warning or an error.
  A price above or below its value is still reported, and contracts with an underlying price and a strike above 0 are checked as before.
- The patched Black functions of `vollib` take their arguments by the names that `vollib` gives them.
  `vollib` calls the underlying price of the Black model `F` and the price of its implied volatility `discounted_option_price`, where the vectorized functions call them `S` and `price`.
  After the import, a call such as `vollib.black.greeks.numerical.delta(flag="c", F=100, K=95, t=0.5, r=0.02, sigma=0.25)` raised `TypeError`, and so did `vollib.black.implied_volatility.implied_volatility` with `discounted_option_price=`.
  The patched functions now take both names, and show the names of `vollib` in their representation and in their signature, which `help()` and editors read.

### Added

- The functions of the pandas API take any one-dimensional input that numpy turns into an array, such as a Polars Series or a pyarrow array.
  They raised `ValueError` for anything but numbers, lists, tuples, numpy arrays and pandas objects.
  An input of one column, such as a Polars DataFrame of one column, gives one value per contract, and one of more columns raises `ValueError`.
- `price_dataframe` raises `TypeError` for a Polars DataFrame or LazyFrame, and names `py_vollib_vectorized.polars.price_dataframe`, which prices them.
  It raised `ValueError: Data type <class 'polars.series.series.Series'> unsupported` for a DataFrame and `TypeError: LazyFrame is not subscriptable` for a LazyFrame.

## 1.0.0 (2026-11-30)

The first release since 0.1.1.
It installs and runs on current versions of Python, numba, numpy, pandas and vollib, corrects the Black model, and fixes `price_dataframe` on frames that do not have the default index.
It adds the same prices, implied volatilities and greeks as Polars expressions, which a compiled plugin evaluates.

Most results are the values of 0.1.1, bit for bit on a comparison of 200,000 contracts: Black-Scholes and Black-Scholes-Merton prices, theta with more than one day to expiration, vega for volatilities of 1% or more, Black-Scholes rho, delta and gamma for underlying prices of 1 or more, and the implied volatility of every price within its bounds.
The results that change are listed first.

### Results that change

- **Black prices are discounted.**
  `vectorized_black` returned the undiscounted price.
  It now multiplies it by `exp(-r * t)`, as `vollib.black.black` does, so `vectorized_implied_volatility_black` recovers the volatility from it ([#13](https://github.com/marcdemers/py_vollib_vectorized/issues/13)).
- **Black greeks are the greeks of the Black model.**
  With `model="black"`, the five greek functions raised `TypeError` ([#28](https://github.com/marcdemers/py_vollib_vectorized/issues/28)), and `get_all_greeks` and `price_dataframe` returned Black-Scholes greeks ([#25](https://github.com/marcdemers/py_vollib_vectorized/issues/25)).
  They now return finite differences of the discounted Black price.
- **Black-Scholes-Merton rho keeps the dividend yield fixed.**
  The dividend yield `q` used to move with the rate, which gave a negative rho for calls.
  Rho is now the numerical rho of vollib.
- **Delta and gamma for underlying prices below 1.**
  They move the underlying price by 1% of itself, as vollib does, instead of by 0.01.
  A move of 0.01 gave NaN for underlying prices of at most 0.01, and large errors just above: at an underlying price of 0.02, gamma was off by 19%.
  For underlying prices of 1 or more the move stays 0.01 and the values do not change.
- **Theta with at most one day to expiration.**
  It is the change of the price down to expiration, so it is 0 at expiration.
  It was the change down to 0.00001 years before expiration, as in vollib, which is positive at expiration and just before it: +0.0253 at expiration for an option at the money on an underlying at 100 with a volatility of 20%.
  With more than one day left, theta stays the change of the price over one day and its values do not change.
- **Vega for volatilities below one volatility point (0.01).**
  Vega moves such a volatility by 1/4096 of itself and scales the change of the price to one point.
  It moved every volatility by one point up and down, as vollib does, which prices at a negative volatility below one point: for a contract with a volatility of 0.92%, vega was 2.6 times the vega of the pricing model.
  On a grid of 89,600 contracts it is now within 0.002% of it wherever vega is more than a billionth of the underlying price.
  From one point up the move stays one point and the values do not change, and neither do they for a volatility of zero or less.
- **Implied volatility is NaN when it does not exist, in every `on_error` mode.**
  For a price below the intrinsic value or above the maximum price of the contract, `on_error="ignore"` used to return 0.0 or infinity.
  A time to expiration, underlying price or strike that is not positive, and a missing input, give NaN for that contract without failing the others.

### Fixed

- A fresh install works again.
  The numba kernels of `py_lets_be_rational` 1.0.1 are now part of this package, so it no longer breaks on `py_lets_be_rational` releases without numba, on Pythons without the `_testcapi` module ([#11](https://github.com/marcdemers/py_vollib_vectorized/issues/11)), or with a `NumbaDeprecationWarning` ([#14](https://github.com/marcdemers/py_vollib_vectorized/issues/14)).
  Python 3.10 to 3.15 are tested ([#17](https://github.com/marcdemers/py_vollib_vectorized/issues/17)).
- `price_dataframe` returns results in the row order of the input for any index.
  With duplicated labels, such as calls and puts concatenated, puts received the implied volatility and greeks of calls ([#16](https://github.com/marcdemers/py_vollib_vectorized/issues/16)); with other non-default indexes the results were NaN.
- Results returned as a `pandas.Series` or a `pandas.DataFrame` have the index of the pandas inputs.
  They had the positions 0, 1, 2... as index, so assigning a result to a frame whose rows were filtered or reordered put the values on the wrong rows, or NaN in their place.
  The inputs are still combined by position: pandas inputs with different indexes now raise `ValueError` when the result is a pandas object. Pass their values, such as `S.to_numpy()`, or ask for `return_as="numpy"`.
- One contract no longer raises `ZeroDivisionError` for the whole call.
  A price with a zero strike, and an implied volatility with a zero strike, underlying price or time to expiration, are NaN for that contract.
- `vectorized_implied_volatility` broadcasts a vector of dividend yields against scalar inputs. It raised `IndexError`.
- `from py_vollib_vectorized import *` works. It raised `AttributeError` because of a missing comma in `__all__`.
- The docstring example of `vectorized_implied_volatility_black` shows the values the function returns ([#24](https://github.com/marcdemers/py_vollib_vectorized/issues/24)), and the docstring examples are now run as tests.
- The documentation of `vectorized_implied_volatility_black` lists `r` before `t`, the order of its arguments. It listed `t` first.
  The docstrings, the quick start, the Polars page and the README now warn that this function and the Polars `implied_volatility_black` take `r` before `t`, as vollib does, where every other function takes `t` first, and show the call with keywords.
- The greeks tests compare with the scalar functions of vollib, captured before they are patched ([#6](https://github.com/marcdemers/py_vollib_vectorized/issues/6)).
- The benchmark of the documentation is corrected and measured again.
  Its figure timed 100,000 contracts at the points for 1 and 10 million contracts, and its loops called the patched functions, which take about 7 times longer per contract than the scalar functions of vollib they stood for.
  Pricing a million contracts and computing their implied volatilities takes about 0.9 seconds with the pandas API, where the fastest loop takes 44.

### Added

- **Polars expressions.**
  `py_vollib_vectorized.polars` has the functions of the pandas API as [Polars](https://pola.rs) expressions: `black`, `black_scholes`, `black_scholes_merton`, `implied_volatility`, `implied_volatility_black`, `delta`, `gamma`, `theta`, `rho`, `vega`, `all_greeks`, which returns the five greeks in one Struct column, and `price_dataframe` for DataFrames and LazyFrames.
  They take column names, expressions or numbers, and work wherever Polars evaluates expressions: in eager and lazy queries, on the in-memory and the streaming engine, in `select`, `with_columns`, `filter`, `group_by` and `over`.
  A plugin written in Rust evaluates them. It follows the design of [polars_ds](https://github.com/abstractqqq/polars_ds_extension), and it is a port of the numba kernels behind the pandas API, so it returns the same numbers.
  A null input gives a null.
  A price that has no implied volatility gives a null as well, without a warning, where the pandas functions give NaN: Polars takes NaN for the greatest number when it compares and sorts.
  Polars is optional: `pip install "py_vollib_vectorized[polars]"` installs it, and Polars 1.0 or later is supported.
  Polars 1.3.0 cannot run the expressions of a plugin in `group_by` and `over`: use another release there.
  Before Polars 1.17, an expression that takes a `polars.Series` as an argument is evaluated on whole columns, not chunk by chunk: these versions hand a plugin one chunk of the frame with the whole Series.
- **`parallel=True`** splits the contracts of one Polars expression over every core.
  Set it for frames in one or a few chunks on the in-memory engine, and in `group_by` and `over`.
  Polars uses every core by itself for frames in many chunks and with the streaming engine, where `parallel=True` is not needed.
  On one thread, the expressions take about half the time of the pandas functions for a million contracts.
  See the [Polars page](https://py-vollib-vectorized.readthedocs.io/en/latest/polars.html) of the documentation for timings.
- **The patch of `vollib` can be turned off.**
  Importing the package still replaces the scalar functions of `vollib` for the whole process, which changes what they return to any other code that calls them.
  `py_vollib_vectorized.unpatch_vollib()` puts the scalar functions back and `py_vollib_vectorized.patch_vollib()` applies the patch again.
  With the environment variable `PY_VOLLIB_VECTORIZED_PATCH_VOLLIB=0`, the import does not patch at all.
  The functions of this package work with and without the patch.
- Flags can be spelled `c`, `p`, `call` or `put` in any letter case, besides `1` and `-1` ([#9](https://github.com/marcdemers/py_vollib_vectorized/issues/9)).
- numpy scalars such as `numpy.int64` and `numpy.float32` are accepted wherever a float is.

### Changed

- The dependency is `vollib>=1.0.11`, the new name of `py_vollib` ([#29](https://github.com/marcdemers/py_vollib_vectorized/issues/29)).
  The functions are patched under both import names, `vollib` and the deprecated `py_vollib`.
- Python 3.10 or later and numba 0.61 or later are required.
  `scipy` and `py_lets_be_rational` are no longer direct requirements.
- An unknown or missing flag raises `ValueError` instead of `KeyError`.
- `get_all_greeks(return_as="dict")` returns numpy arrays instead of lists.
- Numerical delta and gamma differ from the scalar functions of vollib 1.0.11 for underlying prices above 1, because vollib now moves the underlying price by 1% at every price level.
  The move of 0.01 kept here is closer to the analytical greeks: within 3e-7 for delta on a test grid where vollib is within 4e-4.
- Prices and `price_dataframe` take about half the time on a million contracts, and greeks and implied volatilities 25% to 40% less.

### Packaging

- **Wheels are specific to a platform**, because they contain the compiled plugin.
  There is one wheel for each of Linux (x86-64 and aarch64), macOS (Apple silicon and Intel) and Windows (x86-64), and each serves every supported version of Python.
  The Linux x86-64 wheel is 6.5 MB, where the pure Python wheel of 0.1.1 was 30 kB.
  On another platform, pip compiles the plugin from the source distribution, which takes a Rust toolchain (Rust 1.96 or later).
- The package is built with [maturin](https://www.maturin.rs), and `pyproject.toml` replaces `setup.py`.
- `py_vollib_vectorized.__version__` is the version of the installed package. In 0.1.1 it was `0.1`.
- A GitHub Actions workflow lints the Python and Rust sources, builds the wheels and the source distribution, tests them, builds the documentation, and publishes to PyPI when a tag is pushed ([#23](https://github.com/marcdemers/py_vollib_vectorized/issues/23)).

### Acknowledgements

Fixes in this release follow pull requests by @tinix84 (#18), @ortap (#19), @westonplatter (#26) and @traderlife8 (#31).
The Polars plugin follows the design of [polars_ds](https://github.com/abstractqqq/polars_ds_extension).
