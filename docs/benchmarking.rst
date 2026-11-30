:github_url: https://github.com/marcdemers/py_vollib_vectorized

Performance
============

`py_vollib_vectorized` runs compiled code on whole columns of contracts: the pandas API runs :obj:`numba` kernels, and the Polars expressions run a plugin written in Rust.
Both are much faster than calling the scalar functions of `vollib` once per contract.

The table and the figure below show the time to price option contracts with the Black-Scholes model and then to compute the implied volatilities of those prices, for 10 to 10 million contracts.

* ``apply``, ``forloop``, ``iterrows`` and ``listcomp`` call the scalar functions of `vollib` once per contract, in four ways of looping over a :obj:`pandas.DataFrame`.
* ``vectorized`` calls :func:`~py_vollib_vectorized.models.vectorized_black_scholes` and :func:`~py_vollib_vectorized.implied_volatility.vectorized_implied_volatility` on the columns of the same DataFrame.
* ``polars`` evaluates :func:`py_vollib_vectorized.polars.black_scholes` and :func:`py_vollib_vectorized.polars.implied_volatility` on a :obj:`polars.DataFrame`, on one thread, and on every core with ``parallel=True``.

The times are in seconds, and each is the mean of 10 runs.
A run is stopped after 60 seconds, so a time of 60 or more means that the method did not finish.
The compilation of the `numba` kernels, which takes place the first time they run, is not part of the times.

.. include:: _static/benchmark_table.rst

.. image:: _static/benchmark.png
   :width: 100%

For one million contracts, ``apply``, the fastest of the loops, takes 44 seconds.
The pandas API takes 0.90 seconds, the Polars expressions 0.49 seconds on one thread, and 0.037 seconds with ``parallel=True``.

The times were measured on a workstation with an AMD Ryzen Threadripper PRO 5995WX, which has 64 cores, with Python 3.12, vollib 1.0.11, numba 0.68, pandas 3.1 and Polars 2.2.
The workstation was running other programs: between runs of the benchmark, the times of this library on one thread differed by up to 34% for one million contracts.
``benchmark/benchmark.py`` in the repository measures them.
:doc:`polars` has the times of the single functions, and says when to use ``parallel=True``.
