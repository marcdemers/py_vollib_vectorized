:github_url: https://github.com/marcdemers/py_vollib_vectorized

Development
===========

The library holds two implementations of the same calculations.
The pandas API runs `numba` kernels, which are in ``py_vollib_vectorized/``.
The Polars expressions run a plugin written in Rust, which is in ``src/``. `maturin <https://www.maturin.rs>`_ compiles it into the module ``py_vollib_vectorized._internal``.

Building and testing
--------------------

With a `Rust toolchain <https://rustup.rs>`_ installed, build the plugin into the source tree and run the tests:

.. code-block:: none

    pip install maturin
    maturin develop --release --extras test
    pytest

``rust-toolchain.toml`` names the version of Rust that `rustup` uses in the repository.
The first build compiles Polars, which takes ten minutes or more.
Run ``maturin develop --release`` again after a change to the Rust sources.

These are the checks of the continuous integration, which also runs the tests on the wheels it builds:

.. code-block:: none

    ruff check py_vollib_vectorized tests benchmark docs
    cargo fmt --check
    cargo clippy --all-targets --locked -- -D warnings
    python -m sphinx -W -b html docs docs/_build/html

The last one builds this documentation, and needs the packages of ``docs/requirements.txt``.

The plugin
----------

Each expression has two halves, which share the name of a symbol:

* In ``src/``, a function marked ``#[polars_expr]``, such as ``pl_delta`` in ``src/greeks.rs``. It receives the inputs of the expression as Polars Series, and its keyword arguments.
* In ``py_vollib_vectorized/polars/``, a subclass of ``PluginFunction`` that names the symbol and the column that the expression returns, and a documented function that calls it. ``PluginFunction.pl_plugin`` registers the expression with ``polars.plugins.register_plugin_function``.

``src/utils.rs`` is what the expressions share. It checks the inputs, repeats the scalars, leaves out the contracts that have a null input, and computes the others in tasks of 1,024 rows.
A kernel may have no value for a contract, as the implied volatility has none for a price out of its bounds: that contract is null as well.
Only such a kernel keeps one bit per row for its results. The prices and the greeks always have a value, and return the nulls of their inputs.
For ``parallel=True`` it hands the tasks of a call of 2,048 rows or more to a thread pool.
The pool belongs to the copy of Polars that is compiled into the plugin, and has the size of the pool of Polars itself, which ``POLARS_MAX_THREADS`` sets.

No input is copied or converted as a whole column, which would be the work of one thread:

* A task reads its rows where they are. It casts the columns that are not ``Float64``, and reads the flags, for its own rows only.
* A ``Float64`` result has the chunks of the input columns, which keeps it lined up with the frame. When the columns have different chunks, it has the chunks that most of them have, and only the other columns are copied.
  The struct of ``all_greeks`` is written in one chunk, whichever chunks the columns have: of a struct in several chunks that an expression returns, Polars 1.2 to 1.9 keep the first chunk only.
* The tasks write into memory that was not filled with zeros first.

Every expression is registered as elementwise, with and without ``parallel``, so Polars calls it for one chunk or one batch of rows at a time, on its own threads.
On the threads of the streaming engine the tasks run on the calling thread, because Polars does not let its own functions wait for a thread pool there either.
``Contracts::on_streaming_engine`` knows these threads by their name. Polars starts them, so the standard library of the plugin has no name for them, and the function reads the name that Linux keeps in ``/proc/thread-self/comm``.
On other systems it recognises no thread, and the tasks go to the pool.
So would they on Linux if a later version of Polars gave these threads another name: no test fails then, because the results are the same, but ``parallel=True`` costs time on the streaming engine.
Compare the two on the streaming engine when the supported versions of Polars change; ``Contracts::STREAMING_THREADS`` holds the name.

``src/models.rs``, ``src/implied_volatility.rs``, ``src/greeks.rs`` and ``src/lets_be_rational/`` are ports of the `numba` kernels.
They keep the order of the floating point operations of the kernels, so that both implementations return the same numbers.
``tests/test_polars_values.py`` compares the two exactly: a change to a kernel has to be made in both.

Releasing
---------

The version of the library is the one in ``Cargo.toml``. ``__version__`` is the version of the installed package, which `maturin` takes from there, and the documentation reads the same file.

1. Set the version in ``Cargo.toml``, run ``cargo update --workspace`` so that ``Cargo.lock`` records it, and describe the release in ``CHANGELOG.md``.
2. Push a tag that is the version, with or without a leading ``v``: ``1.0.0`` or ``v1.0.0``.

For a tag, the workflow ``.github/workflows/ci.yml`` builds the source distribution and one wheel per platform, tests them, and publishes them to PyPI.
It publishes as a `trusted publisher <https://docs.pypi.org/trusted-publishers/>`_, which is set up once on PyPI for the workflow file ``ci.yml`` and the GitHub environment ``pypi``.

The benchmark
-------------

``python benchmark/benchmark.py`` measures the times of :doc:`benchmarking` and writes the table and the figure into ``docs/_static``.
It takes about 20 minutes, and needs `polars`, `matplotlib`, `seaborn` and `tabulate`.
