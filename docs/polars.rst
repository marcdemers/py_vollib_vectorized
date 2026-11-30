:github_url: https://github.com/marcdemers/py_vollib_vectorized

Polars
======

:obj:`py_vollib_vectorized.polars` prices option contracts in `Polars <https://pola.rs>`_ frames.
Its functions take columns and return expressions.
Polars evaluates them in a compiled plugin, wherever it evaluates expressions: on a :obj:`polars.DataFrame` or a :obj:`polars.LazyFrame`, on the in-memory and the streaming engine, in ``select``, ``with_columns``, ``filter``, ``group_by`` and ``over``.

The plugin is a port of the `numba` kernels behind the pandas functions of this library, and the expressions return the same numbers as those functions.

Installation
------------

Polars is an optional dependency. Install it together with the library:

.. code-block:: none

    pip install "py_vollib_vectorized[polars]"

Polars 1.0 and later are supported.
In Polars 1.3.0 the expressions fail in ``group_by`` and ``over`` with ``this expression cannot run in the group_by context``, as the expressions of other plugins do: use another release there.
``import py_vollib_vectorized`` does not import Polars.
Without Polars, ``import py_vollib_vectorized.polars`` raises an :obj:`ImportError` that shows the command above.
Like ``import py_vollib_vectorized``, it patches `vollib` for the whole process.
The expressions do not need the patch: set the environment variable ``PY_VOLLIB_VECTORIZED_PATCH_VOLLIB`` to ``0`` to import them without it (see :doc:`quick_start`).

Expressions
-----------

The functions have the names of the pandas functions without the ``vectorized_`` prefix, and take the contract fields in the same order.
``all_greeks`` is the counterpart of ``get_all_greeks``.

.. code-block:: python

    >>> import polars as pl
    >>> import py_vollib_vectorized.polars as pvp
    >>> df = pl.DataFrame({
    ...     "flag": ["c", "p"],  # 'c' for call, 'p' for put
    ...     "S": [95.0, 95.0],  # price of the underlying
    ...     "K": [100.0, 90.0],  # strike
    ...     "t": [0.2, 0.2],  # annualized time to expiration
    ...     "r": [0.2, 0.2],  # interest-free rate
    ...     "sigma": [0.2, 0.2],  # implied volatility
    ... })
    >>> priced = df.with_columns(pvp.black_scholes("flag", "S", "K", "t", "r", "sigma"))
    >>> priced.columns
    ['flag', 'S', 'K', 't', 'r', 'sigma', 'Price']
    >>> priced["Price"].round(6).to_list()
    [2.895588, 0.611094]

The implied volatility of those prices is the volatility they were computed with:

.. code-block:: python

    >>> volatility = pvp.implied_volatility("Price", "S", "K", "t", "r", "flag")
    >>> priced.select(volatility.round(6)).to_series().to_list()
    [0.2, 0.2]

:func:`~py_vollib_vectorized.polars.all_greeks` returns the five greeks in one Struct column, which ``unnest`` turns into five columns.
It computes them together from eight option prices per contract, where the five single functions compute eleven.

.. code-block:: python

    >>> greeks = df.select(pvp.all_greeks("flag", "S", "K", "t", "r", "sigma")).unnest("greeks")
    >>> greeks.select(pl.all().round(6)).to_dicts()
    [{'delta': 0.467506, 'gamma': 0.046795, 'theta': -0.0459, 'rho': 0.083035, 'vega': 0.168926},
     {'delta': -0.136447, 'gamma': 0.025739, 'theta': -0.005335, 'rho': -0.027151, 'vega': 0.092838}]

.. list-table::
    :header-rows: 1
    :widths: 30 45 25

    * - Function
      - Arguments
      - Result
    * - ``black``
      - ``flag, F, K, t, r, sigma``
      - ``Price``
    * - ``black_scholes``
      - ``flag, S, K, t, r, sigma``
      - ``Price``
    * - ``black_scholes_merton``
      - ``flag, S, K, t, r, sigma, q``
      - ``Price``
    * - ``implied_volatility``
      - ``price, S, K, t, r, flag, q=None, model="black_scholes"``
      - ``IV``
    * - ``implied_volatility_black``
      - ``price, F, K, r, t, flag``
      - ``IV``
    * - ``delta``, ``gamma``, ``theta``, ``rho``, ``vega``
      - ``flag, S, K, t, r, sigma, q=None, model="black_scholes"``
      - the name of the greek
    * - ``all_greeks``
      - ``flag, S, K, t, r, sigma, q=None, model="black_scholes"``
      - ``greeks``, a Struct of the five greeks
    * - ``price_dataframe``
      - a frame, and the keyword arguments that name its columns
      - the frame with the results as new columns

The results are Float64 columns with the names above; ``alias`` renames them.
`model` is one of ``"black"``, ``"black_scholes"`` and ``"black_scholes_merton"``.
The dividend yield `q` is required by, and only used with, the Black-Scholes-Merton model.
Every expression function also takes ``parallel`` (see `Using every core`_).
See :doc:`pkg_ref/polars` for each function.

.. warning::

    ``implied_volatility_black`` takes the interest rate `r` **before** the time to expiration `t`, as ``vollib.black.implied_volatility.implied_volatility`` and the pandas function do.
    Every other expression, ``implied_volatility`` included, takes `t` before `r`.
    In the wrong order the two give a wrong implied volatility, and no error.

Pass `r` and `t` by keyword to keep them apart. With ``model="black"``, ``implied_volatility`` computes the same values in the order of the other functions:

.. code-block:: python

    >>> futures = pl.DataFrame({"flag": ["c", "p"], "F": [95.0, 95.0], "K": [100.0, 90.0], "price": [0.1, 0.1]})
    >>> black = pvp.implied_volatility_black("price", "F", "K", r=0.05, t=0.5, flag="flag")
    >>> futures.select(black.round(6)).to_series().to_list()
    [0.048898, 0.051543]
    >>> same = pvp.implied_volatility("price", "F", "K", 0.5, 0.05, "flag", model="black")
    >>> futures.select(same.round(6)).to_series().to_list()
    [0.048898, 0.051543]

Arguments
---------

Every contract field is a column name, an expression or a number:

* A string is the name of a column.
* A :obj:`polars.Expr` is used as it is.
* A number is the same for every contract. A :obj:`polars.Series` gives one value per contract.

.. code-block:: python

    >>> twice_as_volatile = pvp.black_scholes(pl.lit("c"), "S", "K", 0.2, 0.2, pl.col("sigma") * 2)
    >>> df.select(twice_as_volatile.round(6)).to_series().to_list()
    [6.283147, 11.602102]

Since a string is a column name, a flag that is the same for every contract is written ``pl.lit("c")`` or ``pl.lit("p")``, or as the number 1 or -1.

Flags are String, Categorical or Enum columns that hold ``c``, ``p``, ``call`` or ``put`` in any letter case, or numeric columns that hold 1 and -1.
The other fields are numeric columns of any type: integers, ``Float32`` and ``Decimal`` columns are cast to ``Float64``.

Missing values
--------------

A null in any input gives a null for that contract, for a Struct and for each of its fields.
This differs from the pandas functions, which raise an exception when a flag is missing.

NaN is a number to Polars, not a missing value.
The price and the greeks of a contract with a NaN input are computed, and the result is the one of the pandas functions: NaN, except for the delta and the gamma of a contract at expiration (`t` equal to 0), which only compare `S` and `K`.

.. code-block:: python

    >>> gaps = pl.DataFrame({"flag": ["c", None, "p"], "S": [100.0, 100.0, float("nan")], "K": [95.0, 95.0, 95.0]})
    >>> gaps.select(pvp.black_scholes("flag", "S", "K", 0.5, 0.01, 0.2).round(6)).to_series().to_list()
    [8.647694, None, nan]

An implied volatility is never NaN: it is null where there is none.
That is for a price below the intrinsic value or above the maximum price of its contract, for a contract whose time to expiration, underlying price or strike is not positive, and for a contract with a NaN input.
The pandas functions return NaN for these contracts. Polars takes NaN for the greatest number when it compares and sorts, and gives NaN for the mean of a column that holds one, so that a NaN would be counted among the highest volatilities; a null is left out.
There is no `on_error` argument, and no warning or exception for such prices.
Below, a call on an underlying at 100 struck at 80 cannot be worth 1 or 150:

.. code-block:: python

    >>> quotes = pl.DataFrame({"price": [1.0, 21.5, 150.0]})
    >>> volatility = pvp.implied_volatility("price", 100.0, 80.0, 0.5, 0.01, pl.lit("c"))
    >>> quotes.select(volatility.round(6)).to_series().to_list()
    [None, 0.280974, None]
    >>> quotes.filter(volatility > 0.2).height
    1
    >>> quotes.select(volatility.fill_null(float("nan")).round(6)).to_series().to_list()
    [nan, 0.280974, nan]

``fill_null(float("nan"))``, as in the last line, gives the values of the pandas functions.

Lazy queries, groups and filters
--------------------------------

An expression can be the input of another expression, of an aggregation or of a filter.

.. code-block:: python

    >>> chain = pl.DataFrame({
    ...     "expiry": ["2027-01", "2027-01", "2027-06", "2027-06"],
    ...     "flag": ["c", "p", "c", "p"],
    ...     "S": [100.0, 100.0, 100.0, 100.0],
    ...     "K": [105.0, 95.0, 105.0, 95.0],
    ...     "t": [0.1, 0.1, 0.5, 0.5],
    ...     "mid": [1.2, 0.9, 4.6, 3.3],
    ... })
    >>> volatility = pvp.implied_volatility("mid", "S", "K", "t", 0.03, "flag")
    >>> chain.select(volatility.round(6)).to_series().to_list()
    [0.230425, 0.226348, 0.215134, 0.218821]
    >>> by_expiry = chain.lazy().group_by("expiry").agg(volatility.mean().round(6).alias("mean_iv"))
    >>> by_expiry.sort("expiry").collect().to_dicts()
    [{'expiry': '2027-01', 'mean_iv': 0.228386}, {'expiry': '2027-06', 'mean_iv': 0.216978}]
    >>> delta = pvp.delta("flag", "S", "K", "t", 0.03, volatility)
    >>> chain.filter(delta.abs() < 0.3).select("expiry", "flag", "K").to_dicts()
    [{'expiry': '2027-01', 'flag': 'c', 'K': 105.0}, {'expiry': '2027-01', 'flag': 'p', 'K': 95.0}]

A lazy query knows the names and the types of the results before it runs: ``collect_schema`` returns them.

Pricing a frame
---------------

:func:`~py_vollib_vectorized.polars.price_dataframe` adds prices or implied volatilities, and the greeks, to a DataFrame or a LazyFrame.
It takes the keyword arguments of the pandas :func:`~py_vollib_vectorized.api.price_dataframe`, without `inplace` and `dtype`:

* with a `sigma_col` it adds ``Price`` and the greeks;
* with a `price_col` it adds ``IV`` and the greeks;
* with both it adds the greeks.

.. code-block:: python

    >>> priced = pvp.price_dataframe(
    ...     chain, flag_col="flag", underlying_price_col="S", strike_col="K", annualized_tte_col="t",
    ...     riskfree_rate_col=0.03, price_col="mid",
    ... )
    >>> priced.columns
    ['expiry', 'flag', 'S', 'K', 't', 'mid', 'IV', 'delta', 'gamma', 'theta', 'rho', 'vega']
    >>> priced.select(pl.col("IV", "delta", "vega").round(6)).to_dicts()
    [{'IV': 0.230425, 'delta': 0.276933, 'vega': 0.105846},
     {'IV': 0.226348, 'delta': -0.213507, 'vega': 0.091983},
     {'IV': 0.215134, 'delta': 0.441936, 'vega': 0.279086},
     {'IV': 0.218821, 'delta': -0.306495, 'vega': 0.248176}]

It differs from the pandas function in four ways:

* The result is the frame with the new columns, where the pandas function returns the new columns alone unless `inplace` is set. A LazyFrame stays lazy.
* The arguments that name columns also accept expressions and numbers, such as the rate above.
* A new column replaces a column of the frame that has its name. Every value is computed from the columns of the input frame first.
* A price that has no implied volatility gives a null in ``IV`` and in the five greeks, which are computed from it. The pandas function gives NaN, except for the delta and the gamma of a contract at expiration, which need no volatility.

Using every core
----------------

Polars calls an expression of this library for the rows of one chunk or of one batch at a time.
How many cores a query uses depends on the engine and on the frame:

* The in-memory engine, which runs the methods of a DataFrame and ``collect()`` by default, evaluates the chunks of a frame on separate threads in ``select`` and ``with_columns``, and a frame in one chunk on one thread.
  ``df.n_chunks()`` returns the number of chunks: a frame built from arrays or lists has one, and so has a frame after ``rechunk()``, while a frame read from a Parquet file or concatenated from other frames often has many.
* The streaming engine, ``collect(engine="streaming")``, cuts every frame into batches of rows and evaluates them on separate threads.

With ``parallel=True`` an expression splits the contracts of each call over every core itself, and returns the same results:

.. code-block:: python

    >>> fast = df.select(pvp.black_scholes("flag", "S", "K", "t", "r", "sigma", parallel=True))
    >>> fast.equals(df.select(pvp.black_scholes("flag", "S", "K", "t", "r", "sigma")))
    True

Set it on the in-memory engine for a frame in one or a few chunks, and in ``group_by`` and ``over``, where that engine evaluates an expression on whole columns.
It is not needed where Polars uses every core already: there the measurements below show no difference beyond their noise.
A call for fewer than 2,048 contracts is computed on one thread with or without it.
The threads are as many as those of Polars: ``pl.thread_pool_size()`` returns their number, and the environment variable ``POLARS_MAX_THREADS`` sets it before Polars is imported.

The times below are for the implied volatilities of 20 million quotes of US options, in milliseconds, each the best of four runs or more, on a workstation with 64 cores and 128 threads.
The frame is the one that ``pl.read_parquet`` returned, in 215 chunks, the same frame in four chunks, or in one chunk after ``rechunk()``.

.. list-table::
    :header-rows: 1

    * - Query
      - ``parallel=False``
      - ``parallel=True``
    * - ``select``, 215 chunks
      - 364
      - 374
    * - ``select``, four chunks
      - 1562
      - 333
    * - ``select``, one chunk
      - 5685
      - 315
    * - ``select`` on the streaming engine, 215 chunks
      - 330
      - 336
    * - ``select`` on the streaming engine, one chunk
      - 340
      - 347
    * - ``select`` of the expression ``over("ticker")``, 2 million quotes in 22 chunks
      - 809
      - 223
    * - ``group_by("ticker").agg``, 2 million quotes in 22 chunks
      - 847
      - 298

On the threads of the streaming engine an expression computes its contracts itself, whatever `parallel` is, as the functions of Polars do.
It knows these threads by their name, which it can only read on Linux.
On macOS and Windows, ``parallel=True`` hands the batches of a streaming query to a thread pool instead, which took 19% longer when it was measured on Linux: leave it off with the streaming engine on these systems.

The type of the flags matters in a frame of one chunk.
Polars converts a Categorical or an Enum column on one thread before it hands the column to a plugin.
With ``parallel=True``, the Black price of the 20 million contracts in one chunk took 460 ms with Categorical flags and 257 ms with Enum flags, against 141 ms with String flags and 47 ms with flags that are the numbers 1 and -1 in an ``Int8`` column.

The times below are for one million contracts on the same workstation, in milliseconds, each the best of six runs or more.
The workstation was running other programs: between three measurements of one build, the times of the expressions on one thread differed by up to 8%, and the other times by up to 28%.
On one thread, the plugin does the work of the pandas functions in about half the time.
Polars also evaluates the expressions of one ``select`` or ``with_columns`` on separate threads.

.. list-table::
    :header-rows: 1

    * - Call
      - pandas function
      - Polars expression
      - ``parallel=True``
      - streaming engine
    * - Black-Scholes price
      - 200
      - 82
      - 10
      - 14
    * - Implied volatility
      - 540
      - 310
      - 11
      - 13
    * - Delta
      - 287
      - 133
      - 12
      - 12
    * - All greeks
      - 981
      - 482
      - 22
      - 21
    * - ``price_dataframe``, implied volatility and greeks from prices
      - 1793
      - 825
      - 38
      - 28

Errors
------

* An unknown `model`, and a Black-Scholes-Merton expression without `q`, raise :obj:`ValueError` when the expression is created.
* A flag that is not one of the accepted values, and a column of a type that is not accepted, fail the query with a :obj:`polars.exceptions.ComputeError` that names the value or the column. A lazy query fails when it is collected.
* Inputs of different lengths fail the query with a :obj:`polars.exceptions.ComputeError` or a :obj:`polars.exceptions.ShapeError`, depending on the engine.
