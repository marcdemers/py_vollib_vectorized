import numpy as np

from ._model_calls import _black_scholes_merton_vectorized_call, _black_vectorized_call, _black_scholes_vectorized_call
from .util.data_format import PandasResult, _preprocess_flags, maybe_format_data_and_broadcast


def vectorized_black(flag, F, K, t, r, sigma, *, return_as="dataframe", dtype=np.float64):
    """
    Price a Future option using the Black model.
    The price is discounted at the rate `r`, as in `vollib.black.black`.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param F: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility (as a decimal, i.e. 0.10 for 10%).
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: The price of the option.

    >>> import vollib.black
    >>> import py_vollib_vectorized
    >>> flag = ['c', 'p']
    >>> F = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> vollib.black.black(flag, F, K, t, r, sigma, return_as='numpy')
    array([1.47392948, 1.3298214 ])
    >>> py_vollib_vectorized.vectorized_black(flag, F, K, t, r, sigma, return_as='numpy')  # equivalent
    array([1.47392948, 1.3298214 ])
    """
    inputs = (flag, F, K, t, r, sigma)
    flag = _preprocess_flags(flag, dtype=dtype)
    flag, F, K, t, r, sigma = maybe_format_data_and_broadcast(flag, F, K, t, r, sigma, dtype=dtype)

    prices = _black_vectorized_call(flag, F, K, t, r, sigma)

    return PandasResult.series(prices, "Price", return_as, inputs)


def vectorized_black_scholes(flag, S, K, t, r, sigma, *, return_as="dataframe", dtype=np.float64):
    """
    Price an option using the Black-Scholes model.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param S: The underlying asset price
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The interest free rate.
    :param sigma: The Implied Volatility (as a decimal, i.e. 0.10 for 10%).
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: The price of the option.

    >>> import vollib.black_scholes
    >>> import py_vollib_vectorized
    >>> flag = ['c', 'p']
    >>> S = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> vollib.black_scholes.black_scholes(flag, S, K, t, r, sigma, return_as='numpy')
    array([2.89558836, 0.61109351])
    >>> py_vollib_vectorized.vectorized_black_scholes(flag, S, K, t, r, sigma, return_as='numpy')  # equivalent
    array([2.89558836, 0.61109351])
    """
    inputs = (flag, S, K, t, r, sigma)
    flag = _preprocess_flags(flag, dtype=dtype)
    S, K, sigma, t, r, flag = maybe_format_data_and_broadcast(S, K, sigma, t, r, flag, dtype=dtype)

    prices = _black_scholes_vectorized_call(flag, S, K, t, r, sigma)

    return PandasResult.series(prices, "Price", return_as, inputs)


def vectorized_black_scholes_merton(flag, S, K, t, r, sigma, q, *, return_as="dataframe", dtype=np.float64):
    """
    Price an option using the Black-Scholes-Merton model.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param S: The underlying asset price
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The interest free rate.
    :param sigma: The Implied Volatility (as a decimal, i.e. 0.10 for 10%).
    :param q: The annualized continuous dividend yield.
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: The price of the option.

    >>> import vollib.black_scholes_merton
    >>> import py_vollib_vectorized
    >>> flag = ['c', 'p']
    >>> S = [95, 99]
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> q = 0
    >>> vollib.black_scholes_merton.black_scholes_merton(flag, S, K, t, r, sigma, q, return_as='numpy')
    array([2.89558836, 0.23536284])
    >>> py_vollib_vectorized.vectorized_black_scholes_merton(flag, S, K, t, r, sigma, q, return_as='numpy')  # equivalent
    array([2.89558836, 0.23536284])
    """
    inputs = (flag, S, K, t, r, sigma, q)
    flag = _preprocess_flags(flag, dtype=dtype)
    flag, S, K, t, r, sigma, q = maybe_format_data_and_broadcast(flag, S, K, t, r, sigma, q, dtype=dtype)

    prices = _black_scholes_merton_vectorized_call(flag, S, K, t, r, sigma, q)

    return PandasResult.series(prices, "Price", return_as, inputs)
