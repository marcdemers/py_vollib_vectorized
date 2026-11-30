:github_url: https://github.com/marcdemers/py_vollib_vectorized

Installation
============

py_vollib_vectorized requires Python 3.10+.
It installs `vollib`, `numba`, `numpy` and `pandas`.
`Polars <https://pola.rs>`_ is optional: only the Polars expressions need it (see :doc:`polars`).

Via pip
-------------------------

.. code-block:: none

    pip install py_vollib_vectorized

With Polars, for the Polars expressions:

.. code-block:: none

    pip install "py_vollib_vectorized[polars]"

The wheels contain the compiled plugin that evaluates the Polars expressions.
There are wheels for Linux (x86-64 and aarch64), macOS (Apple silicon and Intel) and Windows (x86-64), and each of them serves every supported version of Python.

On an Intel Mac, use Python 3.13 or earlier: `numba` has published no wheels for that platform since its version 0.62.

From source
-------------------------

A source installation compiles the plugin, which takes a `Rust toolchain <https://rustup.rs>`_ and ten minutes or more.
`rustup` installs the version of Rust that the sources name, 1.96. Without `rustup`, Rust 1.96 or later is needed.

.. code-block:: none

    git clone https://github.com/marcdemers/py_vollib_vectorized
    cd py_vollib_vectorized
    pip install .

To work on the library, see :doc:`development`.
