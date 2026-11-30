:github_url: https://github.com/marcdemers/py_vollib_vectorized

The functions of :obj:`py_vollib_vectorized.polars`. Each returns a Polars expression, except :func:`~py_vollib_vectorized.polars.price_dataframe`, which returns a frame.
See :doc:`../polars` for how they treat arguments, missing values and contexts.

In the signatures, ``IntoExpr`` is a column name, a :obj:`polars.Expr`, a :obj:`polars.Series` or a number, and ``Model`` is one of ``"black"``, ``"black_scholes"`` and ``"black_scholes_merton"``.

Polars expressions
==================

Models
------

.. autofunction:: py_vollib_vectorized.polars.black

.. autofunction:: py_vollib_vectorized.polars.black_scholes

.. autofunction:: py_vollib_vectorized.polars.black_scholes_merton

Implied Volatility
------------------

.. autofunction:: py_vollib_vectorized.polars.implied_volatility

.. autofunction:: py_vollib_vectorized.polars.implied_volatility_black

Greeks
------

.. autofunction:: py_vollib_vectorized.polars.delta

.. autofunction:: py_vollib_vectorized.polars.gamma

.. autofunction:: py_vollib_vectorized.polars.theta

.. autofunction:: py_vollib_vectorized.polars.rho

.. autofunction:: py_vollib_vectorized.polars.vega

.. autofunction:: py_vollib_vectorized.polars.all_greeks

Frames
------

.. autofunction:: py_vollib_vectorized.polars.price_dataframe
