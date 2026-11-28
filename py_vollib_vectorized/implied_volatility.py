import warnings
import numpy as np

from ._iv_models import implied_volatility_from_a_transformed_rational_guess, forward_price
from ._model_calls import PricingModel
from .util.data_format import PandasResult, _preprocess_flags, maybe_format_data_and_broadcast, _check_below_and_above_intrinsic, _check_minus_above_float

def vectorized_implied_volatility(price, S, K, t, r, flag, q=None, *, on_error="warn",
                                  model="black_scholes", return_as="dataframe",
                                  dtype=np.float64, **kwargs):
    """
    An extremely fast, efficient and accurate Implied Volatility calculator for option/future contracts.
    Inputs can be lists, tuples, floats, :obj:`pd.Series`, or `numpy.arrays`.
    Broadcasting is applied on the inputs.

    :param price: The price of the option.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param q: The annualized continuous dividend yield. It comes after `flag`, whereas the scalar `vollib.black_scholes_merton.implied_volatility.implied_volatility` takes it before `flag`; pass both by keyword to write calls that work with either.
    :param on_error: What to do when a price is below the intrinsic value or above the maximum price of its contract: "raise" raises an exception, "warn" emits a warning and "ignore" does nothing.
    :param model: Must be one of "black_scholes" or "black_scholes_merton". Use `vectorized_implied_volatility_black` for the Black model.
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :param kwargs: Other keyword arguments are ignored.
    :return: :obj:`pd.Series`, :obj:`pd.DataFrame` or :obj:`numpy.array` object containing the implied volatility for each contract. It is NaN for a price outside those bounds, for a time to expiration, underlying price or strike that is not positive, and for missing inputs.

    >>> import vollib.black_scholes_merton.implied_volatility
    >>> import py_vollib_vectorized
    >>> price = 0.10
    >>> S = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> flag = ['c', 'p']
    >>> vollib.black_scholes_merton.implied_volatility.implied_volatility(price, S, K, t, r, flag, q=0, return_as='numpy')
    array([0.02621257, 0.12585767])
    >>> py_vollib_vectorized.vectorized_implied_volatility(price, S, K, t, r, flag, q=0, model='black_scholes_merton',return_as='numpy')  # equivalent
    array([0.02621257, 0.12585767])
    """
    inputs = (price, S, K, t, r, flag, q)
    pricing_model = PricingModel.from_name(model)
    flag = _preprocess_flags(flag, dtype)
    if pricing_model is PricingModel.BLACK_SCHOLES_MERTON:
        if q is None:
            raise ValueError("Must pass a `q` to black scholes merton model (annualized continuous dividend yield).")
        price, S, K, t, r, flag, q = maybe_format_data_and_broadcast(price, S, K, t, r, flag, q, dtype=dtype)
    else:
        price, S, K, t, r, flag = maybe_format_data_and_broadcast(price, S, K, t, r, flag, dtype=dtype)

    assert on_error in ["warn", "ignore", "raise"], "`on_error` must be 'warn', 'ignore' or 'raise'."

    deflater = np.exp(-r * t)

    if np.any(deflater == 0) and on_error != "ignore":
        if on_error == "warn":
            warnings.warn(
                "Unexpected value encountered in Interest Free Rate (r) or Annualized time to expiration (t). Are you sure the time to expiration is annualized?",
                stacklevel=2)
        elif on_error == "raise":
            raise ValueError(
                "Unexpected value encountered in Interest Free Rate (r) or Annualized time to expiration (t).")

    undiscounted_option_price = price / deflater

    if pricing_model is PricingModel.BLACK:
        F = S
    elif pricing_model is PricingModel.BLACK_SCHOLES:
        F = forward_price(S, t, r)
    else:
        F = S * np.exp((r - q) * t)

    below_intrinsic, above_max_price = _check_below_and_above_intrinsic(K, F, flag, undiscounted_option_price, on_error)

    sigma_calc = implied_volatility_from_a_transformed_rational_guess(undiscounted_option_price, F, K, t, flag)

    below_min_float, above_max_float = _check_minus_above_float(sigma_calc, on_error)

    # postprocess the results
    sigma_calc[below_intrinsic] = np.nan
    sigma_calc[above_max_price] = np.nan
    sigma_calc[below_min_float] = np.nan
    sigma_calc[above_max_float] = np.nan

    return PandasResult.series(sigma_calc, "IV", return_as, inputs)


def vectorized_implied_volatility_black(price, F, K, r, t, flag, *, on_error="warn", return_as="dataframe",
                                        dtype=np.float64, **kwargs):
    """
    An extremely fast, efficient and accurate Implied Volatility calculator for option/future contracts.
    Inputs can be lists, tuples, floats, :obj:`pd.Series`, or `numpy.arrays`.
    Broadcasting is applied on the inputs.
    This method should only be used in the black model of pricing.

    .. warning::
        The interest rate `r` comes **before** the time to expiration `t`: the arguments are `(price, F, K, r, t, flag)`.
        That is the order of `vollib.black.implied_volatility.implied_volatility`, which this function replaces.
        `vectorized_implied_volatility` and every other function of this package take `t` before `r`.
        In the wrong order the two give a wrong implied volatility, and no error: pass them by keyword, as in the last example below.

    :param price: The discounted price of the option, as `vectorized_black` returns it.
    :param F: The price of the underlying asset.
    :param K: The strike price.
    :param r: The Interest Free Rate. It comes before `t`.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param on_error: What to do when a price is below the intrinsic value or above the maximum price of its contract: "raise" raises an exception, "warn" emits a warning and "ignore" does nothing.
    :param return_as: To return as a :obj:`pd.Series` object, use "series". To return as a :obj:`pd.DataFrame` object, use "dataframe". Any other value will return a :obj:`numpy.array` object. A pandas result has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :param kwargs: Other keyword arguments are ignored.
    :return: :obj:`pd.Series`, :obj:`pd.DataFrame` or :obj:`numpy.array` object containing the implied volatility for each contract. It is NaN for a price outside those bounds, for a time to expiration, underlying price or strike that is not positive, and for missing inputs.

    >>> import vollib.black.implied_volatility
    >>> import py_vollib_vectorized
    >>> price = 0.10
    >>> F = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> flag = ['c', 'p']
    >>> vollib.black.implied_volatility.implied_volatility(price, F, K, r, t, flag, return_as='numpy')
    array([0.07758129, 0.08177732])
    >>> py_vollib_vectorized.vectorized_implied_volatility_black(price, F, K, r, t, flag, return_as='numpy')  # equivalent
    array([0.07758129, 0.08177732])
    >>> py_vollib_vectorized.vectorized_implied_volatility_black(price, F, K, r=.05, t=.5, flag=flag, return_as='numpy')  # by keyword
    array([0.04889796, 0.05154263])
    """
    return vectorized_implied_volatility(price, F, K, t, r, flag, model="black", on_error=on_error, return_as=return_as,
                                         dtype=dtype)
