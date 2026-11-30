"""
Numba-compiled kernels from py_lets_be_rational 1.0.1, a pure Python implementation of
Peter Jäckel's LetsBeRational (http://jaeckel.org).

They are vendored because the implied volatility solver and the pricing kernels of this package
call them from numba ``nopython`` code, and later py_lets_be_rational releases are plain Python
functions that numba cannot type.

Differences from upstream:

* imports point at this package, and ``maybe_jit`` is ``py_vollib_vectorized.util.jit_helper.maybe_jit``;
* ``DBL_MIN`` and ``DBL_MAX`` come from ``sys.float_info`` instead of ``_testcapi``;
* functions this package does not call are removed.

The upstream license is in the ``LICENSE`` file next to this module.
"""
