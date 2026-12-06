import warnings
import json

import numpy as np
import pandas as pd

from ._numerical_greeks import NumericalGreek, Delta, Gamma, Theta, Rho, Vega
from .models import vectorized_black, vectorized_black_scholes, vectorized_black_scholes_merton
from .implied_volatility import vectorized_implied_volatility
from .util.data_format import PandasResult, _preprocess_flags, maybe_format_data_and_broadcast, _validate_df_col


def price_dataframe(df, *, flag_col=None, underlying_price_col=None, strike_col=None, annualized_tte_col=None,
                    riskfree_rate_col=None,
                    sigma_col=None, price_col=None, dividend_col=None,
                    model="black_scholes", inplace=False, dtype=np.float64):
    """
    Utility function to price a DataFrame of option contracts by specifying the columns corresponding to each value.
    This function automatically calculates option price, option implied volatility and greeks in one call.
    Specifying a `sigma_col` will return the option prices and greeks.
    Specifying a `price_col` will return implied volatilities and greeks.
    Specifying both will return only greeks.

    :param df: Input DataFrame.
    :type df: pd.DataFrame
    :param flag_col: Column containing the flags ('c' or 'call' for calls, 'p' or 'put' for puts, in any letter case, or 1 and -1)
    :type flag_col: str
    :param underlying_price_col: Column containing the price of the underlying.
    :type underlying_price_col: str
    :param strike_col: Column containing the strike price.
    :type strike_col: str
    :param annualized_tte_col: Column containing the annualized time to expiration.
    :type annualized_tte_col: str
    :param riskfree_rate_col: Column containing the risk-free rate.
    :type riskfree_rate_col: str
    :param sigma_col: Column containing the implied volatility (if unspecified, will be calculated).
    :type sigma_col: str
    :param price_col: Column containing the price of the option (if unspecified, will be calculated).
    :type price_col: str
    :param dividend_col: Column containing the annualized continuous dividend yield (only for Black-Scholes-Merton).
    :type dividend_col: str
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :type model: str
    :param inplace: Whether to modify the input dataframe inplace (columns will be added) or return a :obj:`pd.DataFrame` with the result.
    :type inplace: bool
    :param dtype: Data type
    :type dtype: dtype
    :return: None if inplace is True or a :obj:`pd.DataFrame` object containing the desired calculations if inplace is False.
    :rtype: :obj:`pd.DataFrame`

    >>> df = pd.DataFrame()
    >>> df['Flag'] = ['c', 'p']
    >>> df['S'] = 95
    >>> df['K'] = [100, 90]
    >>> df['T'] = 0.2
    >>> df['R'] = 0.2
    >>> df['IV'] = 0.2
    >>> price_dataframe(df, flag_col='Flag', underlying_price_col='S', strike_col='K', annualized_tte_col='T', riskfree_rate_col='R', sigma_col='IV', model='black_scholes', inplace=False)
        Price 	    delta 	    gamma 	    theta 	    rho 	    vega
    0 	2.895588 	0.467506 	0.046795 	-0.045900 	0.083035 	0.168926
    1 	0.611094 	-0.136447 	0.025739 	-0.005335 	-0.027151 	0.092838
    """
    if type(df).__module__.split(".")[0] == "polars":
        raise TypeError("`price_dataframe` takes a pandas DataFrame. For a Polars DataFrame or LazyFrame, use "
                        "`py_vollib_vectorized.polars.price_dataframe`, which takes the same column arguments.")
    assert flag_col is not None, "You must specify a `flag_col` argument!"
    assert underlying_price_col is not None, "You must specify a `underlying_price_col` argument!"
    assert strike_col is not None, "You must specify a `strike_col` argument!"
    assert annualized_tte_col is not None, "You must specify a `annualized_tte_col` argument!"
    assert riskfree_rate_col is not None, "You must specify a `riskfree_rate_col` argument!"

    for col in [flag_col, underlying_price_col, strike_col, annualized_tte_col, riskfree_rate_col]:
        _validate_df_col(col, df)

    flag = df[flag_col]
    S = df[underlying_price_col]
    K = df[strike_col]
    t = df[annualized_tte_col]
    r = df[riskfree_rate_col]

    flag = _preprocess_flags(flag, dtype=dtype)
    S, K, t, r, flag = maybe_format_data_and_broadcast(S, K, t, r, flag, dtype=dtype)

    if price_col is None and sigma_col is None:
        raise ValueError("You must specify either `sigma_col`, `price_col`, or both!")
    if price_col is not None and sigma_col is not None:
        warnings.warn(
            "Both `price_col` and `sigma_col` were specified. If these two calculations were not calculated using the same "
            "library, this may lead to inconsistencies.",
            stacklevel=2)

    price, sigma, q = None, None, None
    if price_col is not None:
        _validate_df_col(price_col, df)
        price = maybe_format_data_and_broadcast(df[price_col], dtype=dtype)[0]
    if sigma_col is not None:
        _validate_df_col(sigma_col, df)
        sigma = maybe_format_data_and_broadcast(df[sigma_col], dtype=dtype)[0]
    if model == "black_scholes_merton":
        if dividend_col is None:
            raise ValueError("You must specify a `dividend_col` value with `black_scholes_merton` model.")
        _validate_df_col(dividend_col, df)
        q = maybe_format_data_and_broadcast(df[dividend_col], dtype=dtype)[0]

    results = {}
    if price is None:
        if model == "black":
            results["Price"] = vectorized_black(flag, S, K, t, r, sigma, return_as="numpy")
        elif model == "black_scholes":
            results["Price"] = vectorized_black_scholes(flag, S, K, t, r, sigma, return_as="numpy")
        elif model == "black_scholes_merton":
            results["Price"] = vectorized_black_scholes_merton(flag, S, K, t, r, sigma, q, return_as="numpy")
        else:
            raise ValueError("Model must be one of: `black`, `black_scholes`, `black_scholes_merton`")
    elif sigma is None:
        sigma = vectorized_implied_volatility(price, S, K, t, r, flag, q=q, model=model, return_as="numpy")
        results["IV"] = sigma
    results.update(get_all_greeks(flag, S, K, t, r, sigma, q, model=model, return_as="dict"))

    if not inplace:
        return pd.DataFrame(results, index=df.index)
    for column, values in results.items():
        df[column] = values


def get_all_greeks(flag, S, K, t, r, sigma, q=None, *,  model="black_scholes", return_as="dataframe", dtype=np.float64):
    """
    Utility function that returns all contract greeks, as specified by the pricing model `model`.
    Broadcasting is applied on the inputs.

    :param flag: For each contract, this should be specified as `c` or `call` for a call option and `p` or `put` for a put option (in any letter case), or as 1 and -1.
    :param S: The price of the underlying asset.
    :param K: The strike price.
    :param t: The annualized time to expiration. Must be positive. For small TTEs, use a small value (1e-3).
    :param r: The Interest Free Rate.
    :param sigma: The Implied Volatility.
    :param q: The annualized continuous dividend yield.
    :param model: Must be one of 'black', 'black_scholes' or 'black_scholes_merton'.
    :param return_as: To return as a :obj:`pd.DataFrame` object, use "dataframe". To return as a `json` object, use "json". Any other value will return a python dictionary. The DataFrame has the index of the pandas inputs, which must share one index.
    :param dtype: Data type.
    :return: :obj:`pd.DataFrame`, :obj:`json` string, or :obj:`dict` object containing the greeks for each contract.

    >>> flag = ['c', 'p']
    >>> S = 95
    >>> K = [100, 90]
    >>> t = .2
    >>> r = .2
    >>> sigma = .2
    >>> get_all_greeks(flag, S, K, t, r, sigma, model='black_scholes', return_as='dict')
    {'delta': array([ 0.46750566, -0.1364465 ]),
     'gamma': array([0.0467948, 0.0257394]),
     'theta': array([-0.04589963, -0.00533543]),
     'rho': array([ 0.0830349 , -0.02715114]),
     'vega': array([0.16892575, 0.0928379 ])}
    """
    arguments = NumericalGreek.kernel_arguments(flag, S, K, t, r, sigma, q, model, dtype)
    greeks = {greek.name: greek.kernel(*arguments) for greek in (Delta, Gamma, Theta, Rho, Vega)}

    if return_as == "dataframe":
        return PandasResult.frame(greeks, (flag, S, K, t, r, sigma, q))
    elif return_as == "json":
        return json.dumps({k: v.tolist() for k, v in greeks.items()})
    return greeks
