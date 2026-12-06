import numpy as np

from ._numerical_greeks import Delta, Gamma, Rho, Theta, Vega


def delta(flag, S, K, t, r, sigma, q=None, *, model="black_scholes", return_as="dataframe", dtype=np.float64):
    """
    Return the delta of a contract, as specified by the pricing model `model`.
    It is the central finite difference of the price for a move of 0.01 in the underlying price,
    or of 1% of the underlying price when that price is below 1.
    The scalar function of `vollib` moves the underlying price by 1% at every price level, so above 1 its delta
    is further from the analytical delta and can differ from this one in the fourth decimal place.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: :obj:`pd.Series`, :obj:`pd.DataFrame` or :obj:`numpy.array` object containing the delta for each contract.

    >>> import vollib.black_scholes.greeks.numerical
    >>> import py_vollib_vectorized
    >>> flag = ['c', 'p']
    >>> S = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> vollib.black_scholes.greeks.numerical.delta(flag, S, K, t, r, sigma, return_as='numpy')
    array([ 0.46750566, -0.1364465 ])
    >>> py_vollib_vectorized.vectorized_delta(flag, S, K, t, r, sigma, model='black_scholes', return_as='numpy')  # equivalent
    array([ 0.46750566, -0.1364465 ])
    """
    return Delta.evaluate(flag, S, K, t, r, sigma, q, model, return_as, dtype)


def theta(flag, S, K, t, r, sigma, q=None, *,  model="black_scholes", return_as="dataframe", dtype=np.float64):
    """
    Return the theta of a contract, as specified by the pricing model `model`.
    Theta is the change of the price when one day, 1/365 of a year, passes.
    With at most one day to expiration it is the change down to expiration, which is 0 at expiration.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: :obj:`pd.Series`, :obj:`pd.DataFrame` or :obj:`numpy.array` object containing the theta for each contract.

    >>> import vollib.black_scholes.greeks.numerical
    >>> import py_vollib_vectorized
    >>> flag = ['c', 'p']
    >>> S = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> vollib.black_scholes.greeks.numerical.theta(flag, S, K, t, r, sigma, return_as='numpy')
    array([-0.04589963, -0.00533543])
    >>> py_vollib_vectorized.vectorized_theta(flag, S, K, t, r, sigma, model='black_scholes', return_as='numpy')  # equivalent
    array([-0.04589963, -0.00533543])
    """
    return Theta.evaluate(flag, S, K, t, r, sigma, q, model, return_as, dtype)


def vega(flag, S, K, t, r, sigma, q=None, *, model="black_scholes", return_as="dataframe", dtype=np.float64):
    """
    Return the vega of a contract, as specified by the pricing model `model`.
    Vega is the change of the price for one volatility point (0.01): the difference of the prices just above and just below `sigma`, which moves by 1/4096 of itself, scaled to one point.
    vollib moves the volatility by one point up and down instead, which prices at a negative volatility below one point, and is too wide for low volatilities and for strikes away from the money: it is off by more than 1% for most contracts away from the money with a volatility below 5%.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: :obj:`pd.Series`, :obj:`pd.DataFrame` or :obj:`numpy.array` object containing the vega for each contract.

    >>> import vollib.black_scholes.greeks.numerical
    >>> import py_vollib_vectorized
    >>> flag = ['c', 'p']
    >>> S = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> vollib.black_scholes.greeks.numerical.vega(flag, S, K, t, r, sigma, return_as='numpy')
    array([0.16892925, 0.09291924])
    >>> py_vollib_vectorized.vectorized_vega(flag, S, K, t, r, sigma, model='black_scholes', return_as='numpy')  # equivalent
    array([0.16892925, 0.09291924])
    """
    return Vega.evaluate(flag, S, K, t, r, sigma, q, model, return_as, dtype)


def rho(flag, S, K, t, r, sigma, q=None, *, model="black_scholes", return_as="dataframe", dtype=np.float64):
    """
    Return the rho of a contract, as specified by the pricing model `model`.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: :obj:`pd.Series`, :obj:`pd.DataFrame` or :obj:`numpy.array` object containing the rho for each contract.

    >>> import vollib.black_scholes.greeks.numerical
    >>> import py_vollib_vectorized
    >>> flag = ['c', 'p']
    >>> S = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> vollib.black_scholes.greeks.numerical.rho(flag, S, K, t, r, sigma, return_as='numpy')
    array([ 0.0830349 , -0.02715114])
    >>> py_vollib_vectorized.vectorized_rho(flag, S, K, t, r, sigma, model='black_scholes', return_as='numpy')  # equivalent
    array([ 0.0830349 , -0.02715114])
    """
    return Rho.evaluate(flag, S, K, t, r, sigma, q, model, return_as, dtype)


def gamma(flag, S, K, t, r, sigma, q=None, *,  model="black_scholes", return_as="dataframe", dtype=np.float64):
    """
    Return the gamma of a contract, as specified by the pricing model `model`.
    It is the second central finite difference of the price for a move of 0.01 in the underlying price,
    or of 1% of the underlying price when that price is below 1.
    The scalar function of `vollib` moves the underlying price by 1% at every price level, so above 1 its gamma
    is further from the analytical gamma and can differ from this one in the fourth decimal place.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: :obj:`pd.Series`, :obj:`pd.DataFrame` or :obj:`numpy.array` object containing the gamma for each contract.

    >>> import vollib.black_scholes.greeks.numerical
    >>> import py_vollib_vectorized
    >>> flag = ['c', 'p']
    >>> S = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> vollib.black_scholes.greeks.numerical.gamma(flag, S, K, t, r, sigma, return_as='numpy')
    array([0.0467948, 0.0257394])
    >>> py_vollib_vectorized.vectorized_gamma(flag, S, K, t, r, sigma, model='black_scholes', return_as='numpy')  # equivalent
    array([0.0467948, 0.0257394])
    """
    return Gamma.evaluate(flag, S, K, t, r, sigma, q, model, return_as, dtype)
