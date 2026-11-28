:github_url: https://github.com/marcdemers/py_vollib_vectorized

.. role:: underline
    :class: underline

py_vollib_vectorized documentation
================================================

The `py_vollib_vectorized` library provides an easy and intuitive interface for pricing thousands of option contracts and calculating greeks.
It is built on top of the `vollib` library (formerly named `py_vollib`), and provides an API to the patches.
Upon import, it will automatically patch the corresponding `vollib` functions to support vectorization.
The deprecated `py_vollib` import name refers to the same functions, so code that still imports `py_vollib` is patched too.
The patch applies to the whole process, and can be turned off (see :doc:`quick_start`).
Inputs can then be passed as tuples, lists, `numpy.array`, `pandas.Series` or `pandas.DataFrame` objects.

On top of vectorization, this library includes a number of additional speedups (see Performance).

The same prices, implied volatilities and greeks are available as `Polars <https://pola.rs>`_ expressions, which a compiled plugin evaluates on DataFrames and LazyFrames (see :doc:`polars`).

.. toctree::
    :glob:
    :maxdepth: 1

    installation
    quick_start


.. toctree::
    :glob:
    :maxdepth: 1
    :caption: Package Reference

    pkg_ref/models
    pkg_ref/iv
    pkg_ref/greeks


.. toctree::
    :glob:
    :maxdepth: 1
    :caption: API

    api/api


.. toctree::
    :glob:
    :maxdepth: 1
    :caption: Polars

    polars
    pkg_ref/polars


.. toctree::
    :glob:
    :maxdepth: 1
    :caption: Benchmarking

    benchmarking


.. toctree::
    :glob:
    :maxdepth: 1
    :caption: Development

    development



Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`

