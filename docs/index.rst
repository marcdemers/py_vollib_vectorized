:github_url: https://github.com/marcdemers/py_vollib_vectorized

.. role:: underline
    :class: underline

py_vollib_vectorized documentation
================================================

The `py_vollib_vectorized` library provides an easy and intuitive interface for pricing thousands of option contracts and calculating greeks.
It is built on top of the `vollib` library (formerly named `py_vollib`), and provides an API to the patches.
Upon import, it will automatically patch the corresponding `vollib` functions to support vectorization.
The deprecated `py_vollib` import name refers to the same functions, so code that still imports `py_vollib` is patched too.
Inputs can then be passed as tuples, lists, `numpy.array`s, `pandas.Series` or `pandas.DataFrame`s.

On top of vectorization, this library includes a number of additional speedups (see Performance).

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
    :caption: Benchmarking

    benchmarking



Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`

