import doctest
import importlib

import numpy as np
import pandas as pd
import pytest

from py_vollib_vectorized import api, greeks, implied_volatility, models


@pytest.mark.parametrize("module", [models, greeks, implied_volatility, api], ids=lambda module: module.__name__)
def test_docstring_examples_show_the_values_the_functions_return(module):
    names = {"np": np, "pd": pd, "price_dataframe": api.price_dataframe, "get_all_greeks": api.get_all_greeks}
    results = doctest.testmod(module, extraglobs=names, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert results.attempted > 0
    assert results.failed == 0


@pytest.mark.parametrize("name", ["", ".models", ".implied_volatility", ".greeks", ".api"])
def test_polars_docstring_examples_show_the_values_the_functions_return(name):
    pytest.importorskip("polars")
    module = importlib.import_module("py_vollib_vectorized.polars" + name)
    results = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert results.attempted > 0
    assert results.failed == 0
