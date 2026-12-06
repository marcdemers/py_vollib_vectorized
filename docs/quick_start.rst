:github_url: https://github.com/marcdemers/py_vollib_vectorized

Quick start
============

Philosophy
-------------------------

The philosophy of :obj:`py_vollib_vectorized` is to provide seamless integration of vectorization into the `vollib <http://www.vollib.org/documentation/python/1.0.2/>`_ library, formerly named `py_vollib`.
:obj:`py_vollib_vectorized` also possesses an API which simplifies the process of obtaining all option greeks for option contracts.


Monkey-patching
------------------------

Upon import, :obj:`py_vollib_vectorized` monkey-patches (i.e. replaces) all relevant functions in :obj:`vollib` to make them accept floats as well as :obj:`list`, :obj:`tuple`, :obj:`numpy.array` or :obj:`pandas.Series`.
The calculations are therefore much faster and more memory efficient, which is in some cases a benefit, in others a necessity.
The deprecated :obj:`py_vollib` import name refers to the same functions, so they are patched under both names.

.. warning::

    The patch changes `vollib` for the whole process, not only for the module that imports :obj:`py_vollib_vectorized`.
    From the import on, a scalar call such as ``vollib.black_scholes.black_scholes('c', 100, 90, .5, .01, .2)`` returns a :obj:`pandas.DataFrame` instead of a float, also in other code of the same process that calls `vollib`.
    `Using vollib without the patch`_ shows how to turn the patch off.

The example below shows that the monkey-patch is applied to the :meth:`vollib.black_scholes.black_scholes` function.
You can confirm this by printing the function definition.

.. code-block:: python

    >>> import py_vollib_vectorized
    >>> from vollib.black_scholes import black_scholes
    >>> black_scholes # check if the monkey-patch is applied.
    Vectorized implementation of <black_scholes(flag, S, K, t, r, sigma)>
    >>> flag = 'c'  # 'c' for call, 'p' for put
    >>> S = 95  # price of the underlying
    >>> K = 100  # strike
    >>> t = .2  # annualized time to expiration
    >>> r = .2  # interest-free rate
    >>> sigma = .2  # implied volatility
    >>> black_scholes(flag, S, K, t, r, sigma, return_as='numpy')
    array([2.89558836])

Import :obj:`py_vollib_vectorized` before you bind a function with ``from vollib... import ...``.
A name bound before the patch keeps referring to the scalar function.

The patched functions calculate the same values as the scalar functions they replace, and return them as a :obj:`pandas.DataFrame` unless the `return_as` argument says otherwise.
They differ from the scalar functions in five ways:

* By default, a price that has no implied volatility gives NaN and a warning instead of an exception (see `on_error` below).
* :meth:`vollib.black_scholes_merton.implied_volatility.implied_volatility` takes the dividend yield `q` after `flag`, not before it. Pass both by keyword to write calls that work with and without the patch.
* For an underlying price of 1 or more, the numerical delta and gamma move the underlying price by 0.01, where the scalar functions move it by 1%. The smaller move is closer to the analytical greeks, and the two can differ in the fourth decimal place.
* With at most one day to expiration, the numerical theta is the change of the price down to expiration, which is 0 at expiration. The scalar function stops 0.00001 years before expiration, so its theta is positive at expiration and just before it. With more than one day left, both are the change of the price over one day.
* For a volatility below one volatility point (0.01), the numerical vega moves the volatility by 1/4096 of itself and scales the change of the price to one point. The scalar function moves it by one point up and down, which prices at a negative volatility: on real contracts with a volatility just below 1%, that vega was up to 2.6 times the vega of the pricing model. From one point up, both move the volatility by one point.


Using vollib without the patch
------------------------------

Nothing in this library needs the patch.
:func:`~py_vollib_vectorized.models.vectorized_black_scholes`, :func:`~py_vollib_vectorized.implied_volatility.vectorized_implied_volatility` and the other ``vectorized_`` functions, :func:`~py_vollib_vectorized.api.get_all_greeks`, :func:`~py_vollib_vectorized.api.price_dataframe` and the Polars expressions return the same results with and without it.
There are two ways to keep the scalar functions of `vollib`:

* Set the environment variable ``PY_VOLLIB_VECTORIZED_PATCH_VOLLIB`` to ``0`` (or ``false``, ``no`` or ``off``) before the first import of :obj:`py_vollib_vectorized`. The import then leaves `vollib` as it is.
* Call :func:`py_vollib_vectorized.unpatch_vollib` after the import. It puts the scalar functions back, and :func:`py_vollib_vectorized.patch_vollib` applies the patch again.

.. code-block:: python

    >>> import vollib.black_scholes
    >>> py_vollib_vectorized.unpatch_vollib()
    >>> print(vollib.black_scholes.black_scholes('c', 100, 90, .5, .01, .2))  # the scalar function of vollib
    12.11158143496968
    >>> py_vollib_vectorized.vectorized_black_scholes('c', 100, 90, .5, .01, .2, return_as='numpy')
    array([12.11158143])
    >>> py_vollib_vectorized.patch_vollib()
    >>> vollib.black_scholes.black_scholes('c', 100, 90, .5, .01, .2, return_as='numpy')
    array([12.11158143])

Both functions act on the modules of `vollib`.
A name that was bound with ``from vollib... import ...`` keeps the function it was bound to, as ``black_scholes`` does above.


Argument order
------------------------

The functions take the time to expiration `t` before the interest rate `r`, with one exception.

.. warning::

    :func:`~py_vollib_vectorized.implied_volatility.vectorized_implied_volatility_black` takes `r` **before** `t`: its arguments are ``(price, F, K, r, t, flag)``.
    That is the order of ``vollib.black.implied_volatility.implied_volatility``, which it replaces.
    :func:`~py_vollib_vectorized.implied_volatility.vectorized_implied_volatility`, the prices and the greeks take `t` before `r`.
    In the wrong order the two give a wrong implied volatility, and no error.

Pass `r` and `t` by keyword to keep them apart:

.. code-block:: python

    >>> from py_vollib_vectorized import vectorized_implied_volatility_black
    >>> vectorized_implied_volatility_black(0.10, 95, [100, 90], r=.05, t=.5, flag=['c', 'p'], return_as='numpy')
    array([0.04889796, 0.05154263])
    >>> vectorized_implied_volatility_black(0.10, 95, [100, 90], .05, .5, ['c', 'p'], return_as='numpy')  # r, then t
    array([0.04889796, 0.05154263])


Data Format
------------------------

All input arguments are raveled.
In order to avoid conflicts or mispricing, you should supply 0- or 1-dimensional arrays or :obj:`pandas.Series` to :underline:`all` functions.
By default, all input arguments are broadcasted to the largest input argument.
If you supply unbroadcastable inputs (e.g. a 2-item list and a 3-item list), a :obj:`ValueError` is generated.

Again, you can supply the inputs as :obj:`int`, :obj:`float`, :obj:`list`, :obj:`tuple`, :obj:`numpy.array` or :obj:`pandas.Series`, or a mix of all of those.
Any other one-dimensional object that numpy turns into an array works as well, such as a Polars Series or a pyarrow array.
An object of one column counts as one-dimensional, and one of more columns raises a :obj:`ValueError`.
To price a Polars DataFrame, use the Polars expressions (see :doc:`polars`).
You can also ask to return the result in a specific format (see documentation of the specific functions for the accepted formats).


.. code-block:: python

    >>> import pandas as pd
    >>> import py_vollib_vectorized
    >>> from vollib.black_scholes.implied_volatility import implied_volatility
    >>> price = 0.2
    >>> flag = ['c', 'p']  # 'c' for call, 'p' for put
    >>> S = (95, 10)  # price of the underlying
    >>> K = 100  # strike
    >>> t = pd.Series([.2])  # annualized time to expiration
    >>> r = .2  # interest-free rate
    >>> sigma = .2  # implied volatility
    >>> implied_volatility(price, S, K, t, r, flag, return_as='series')
    0    0.034543
    1         NaN
    Name: IV, dtype: float64


Here, the put contract is below the intrinsic price.
Contracts below intrinsic or above maximum price are returned as NaNs, and so are contracts whose time to expiration, underlying price or strike is not positive.
The `on_error` argument chooses whether prices outside those bounds also raise an exception, emit a warning (the default), or are ignored.

A result returned as a :obj:`pandas.Series` or a :obj:`pandas.DataFrame` has the index of the pandas inputs.
It can therefore be assigned to the frame that the inputs come from, whatever the index of that frame:

.. code-block:: python

    >>> from py_vollib_vectorized import vectorized_implied_volatility
    >>> chain = pd.DataFrame(
    ...     {"flag": ["c", "p", "c"], "S": 95.0, "K": [100.0, 90.0, 95.0], "t": 0.2, "r": 0.2, "price": [2.9, 0.6, 5.7]},
    ...     index=["first", "second", "third"],
    ... )
    >>> selected = chain.loc[["third", "first"]].copy()
    >>> selected["IV"] = vectorized_implied_volatility(
    ...     selected["price"], selected["S"], selected["K"], selected["t"], selected["r"], selected["flag"],
    ...     return_as="series",
    ... )
    >>> selected["IV"].round(6)
    third    0.212493
    first    0.200261
    Name: IV, dtype: float64

The inputs are combined by position, not by label, so pandas inputs that have one value per contract must share one index.
With different indexes the functions raise a :obj:`ValueError` instead of labelling the result with one of them: pass the values of such inputs, as in ``selected["K"].to_numpy()``.
A pandas input of one value that is broadcast, such as `t` in the first example, labels no contract, and a result returned as a :obj:`numpy.array` has no labels at all.


Polars
------------------------

The same calculations are available as `Polars <https://pola.rs>`_ expressions, which a compiled plugin evaluates on :obj:`polars.DataFrame` and :obj:`polars.LazyFrame` objects.
They take column names, expressions or numbers, and need Polars to be installed (``pip install "py_vollib_vectorized[polars]"``).

.. code-block:: python

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({"flag": ["c", "p"], "S": [95.0, 95.0], "K": [100.0, 90.0]})
    >>> df.select(pvp.black_scholes("flag", "S", "K", 0.2, 0.2, 0.2).round(6)).to_series().to_list()
    [2.895588, 0.611094]

See :doc:`polars` for the expressions, and for how they treat missing values, lazy queries and groups.
