import importlib
import os
import subprocess
import sys
import warnings

import pytest
from numpy.testing import assert_allclose

import py_vollib_vectorized

from tests.reference import ContractGrid, UpstreamReference


class PatchedPackage:
    """vollib modules as users import them: under `vollib`, or under its deprecated `py_vollib` alias."""

    names = ("vollib", "py_vollib")

    @staticmethod
    def module(package, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return importlib.import_module(f"{package}.{path}")


@pytest.fixture(scope="module")
def few_contracts():
    return ContractGrid.random(count=12, seed=7)


@pytest.mark.parametrize("package", PatchedPackage.names)
@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestVollibIsPatchedOnImport:
    def test_price_function_is_vectorized(self, package, model, few_contracts, upstream):
        function = getattr(PatchedPackage.module(package, model), model)
        assert function.func is getattr(py_vollib_vectorized, f"vectorized_{model}")
        columns = [few_contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        if model == "black_scholes_merton":
            columns.append(few_contracts["q"])
        assert_allclose(function(*columns, return_as="numpy"), upstream.prices(model, few_contracts), rtol=1e-10)

    def test_implied_volatility_function_is_vectorized(self, package, model, few_contracts, upstream):
        function = PatchedPackage.module(package, f"{model}.implied_volatility").implied_volatility
        prices = upstream.prices(model, few_contracts)
        S, K, t, r, flag, q = (few_contracts[name] for name in ("S", "K", "t", "r", "flag", "q"))
        if model == "black":
            assert function.func is py_vollib_vectorized.vectorized_implied_volatility_black
            values = function(prices, S, K, r, t, flag, return_as="numpy")
        elif model == "black_scholes":
            assert function.func is py_vollib_vectorized.vectorized_implied_volatility
            values = function(prices, S, K, t, r, flag, return_as="numpy")
        else:
            assert function.func is py_vollib_vectorized.vectorized_implied_volatility
            values = function(prices, S, K, t, r, flag, q=q, return_as="numpy")
        assert_allclose(values, few_contracts["sigma"], rtol=1e-6)

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_numerical_greek_is_vectorized_for_its_own_model(self, package, model, greek, few_contracts, upstream):
        function = getattr(PatchedPackage.module(package, f"{model}.greeks.numerical"), greek)
        assert function.func is getattr(py_vollib_vectorized, f"vectorized_{greek}")
        columns = [few_contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        if model == "black_scholes_merton":
            columns.append(few_contracts["q"])
        assert_allclose(
            function(*columns, return_as="numpy"), upstream.greeks(model, greek, few_contracts), rtol=1e-6, atol=1e-7
        )


def test_importing_the_package_does_not_import_the_deprecated_alias():
    code = "import sys, py_vollib_vectorized; print('py_vollib' in sys.modules)"
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=environment)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "False"
