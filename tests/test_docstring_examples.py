import doctest
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import py_vollib_vectorized
from py_vollib_vectorized import api, greeks, implied_volatility, models


class Documentation:
    """The pages of the documentation that show interpreter sessions. They are not distributed with the package."""

    directory = Path(__file__).resolve().parent.parent / "docs"
    pages = ("quick_start.rst", "polars.rst")


@pytest.mark.parametrize(
    "module", [py_vollib_vectorized, models, greeks, implied_volatility, api], ids=lambda module: module.__name__
)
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


@pytest.mark.parametrize("page", Documentation.pages)
@pytest.mark.filterwarnings("ignore:Found Below Intrinsic contracts:UserWarning")
def test_documentation_examples_show_the_values_the_functions_return(page):
    pytest.importorskip("polars")
    path = Documentation.directory / page
    if not path.exists():
        pytest.skip("the documentation is not next to the tests")
    results = doctest.testfile(str(path), module_relative=False, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert results.attempted > 0
    assert results.failed == 0
