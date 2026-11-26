import warnings

import numpy as np
import pandas as pd
from vollib.helpers.constants import FLOAT_MAX, MINUS_FLOAT_MAX
from vollib.helpers.exceptions import PriceIsAboveMaximum, PriceIsBelowIntrinsic

binary_flag = {'c': 1, 'p': -1, 'call': 1, 'put': -1, 1: 1, -1: -1, '1': 1, '-1': -1}


def _flag_sign(flag):
    if flag in binary_flag:
        return binary_flag[flag]
    if isinstance(flag, str) and flag.strip().lower() in binary_flag:
        return binary_flag[flag.strip().lower()]
    raise ValueError(
        f"Unsupported flag {flag!r}. Use 'c' or 'call' for a call option and 'p' or 'put' for a put option "
        f"(in any letter case), or 1 and -1.")


def _preprocess_flags(flags, dtype):
    codes, uniques = pd.factorize(np.ravel(np.asarray(flags)))
    if np.any(codes < 0):
        raise ValueError("Flags must not contain missing values.")
    signs = np.array([_flag_sign(unique) for unique in uniques.tolist()], dtype=dtype)
    return signs[codes]


def _maybe_format_data(data, dtype):
    if isinstance(data, (int, float, np.number)):
        return np.array([data], dtype=dtype)
    elif isinstance(data, pd.Series):
        return data.values.astype(dtype)
    elif isinstance(data, pd.DataFrame):
        assert data.shape[1] == 1, "You passed a `pandas.DataFrame` object that contains more than (1) column!"
        return data.values.astype(dtype)
    elif isinstance(data, (list, tuple)):
        return np.array(data, dtype=dtype)
    elif isinstance(data, np.ndarray):
        return data.astype(dtype=dtype)
    raise ValueError(f"Data type {type(data)} unsupported, must be in: list, tuple, np.array, pd.Series.")


def maybe_format_data_and_broadcast(*all_data, dtype):
    data_numpy = tuple(np.ravel(_maybe_format_data(d, dtype=dtype)) for d in all_data)
    return [np.array(a, dtype=dtype) for a in np.broadcast_arrays(*data_numpy)]


def _report_invalid_contracts(invalid, description, exception, on_error):
    if on_error == "ignore" or not np.any(invalid):
        return
    if on_error == "raise":
        raise exception
    warnings.warn("Found {} contracts at index {}".format(description, np.flatnonzero(invalid).tolist()), stacklevel=3)


def _check_below_and_above_intrinsic(Ks, Fs, qs, prices, on_error):
    _intrinsic = np.zeros(shape=Ks.shape)
    _intrinsic[qs < 0] = (Ks - Fs)[qs < 0]
    _intrinsic[qs > 0] = (Fs - Ks)[qs > 0]
    _intrinsic = np.abs(np.maximum(_intrinsic, 0.))

    _max_price = np.zeros(shape=Ks.shape)
    _max_price[qs < 0] = Ks[qs < 0]
    _max_price[qs > 0] = Fs[qs > 0]

    _below_intrinsic = prices < _intrinsic
    _above_max_price = prices >= _max_price
    _report_invalid_contracts(_below_intrinsic, "Below Intrinsic", PriceIsBelowIntrinsic, on_error)
    _report_invalid_contracts(_above_max_price, "Above Maximum Price", PriceIsAboveMaximum, on_error)

    return _below_intrinsic, _above_max_price


def _check_minus_above_float(values, on_error):
    _below_float_min = values == MINUS_FLOAT_MAX
    _above_float_max = values == FLOAT_MAX
    _report_invalid_contracts(_above_float_max, "PriceAboveMaximum", PriceIsAboveMaximum, on_error)
    _report_invalid_contracts(_below_float_min, "PriceBelowMaximum", PriceIsBelowIntrinsic, on_error)
    return _below_float_min, _above_float_max


def _validate_df_col(col, df):
    if not isinstance(col, str):
        raise ValueError(f"Column {col} must be a string!")
    elif col not in df:
        raise ValueError(f"Column {col} not found in dataframe!")
