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


class FreshInterpreter:
    """Runs code in a new interpreter that finds the packages of this one, with further environment variables."""

    @staticmethod
    def output(code, **variables):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), **variables}
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=environment)
        assert completed.returncode == 0, completed.stderr
        return completed.stdout.strip()


def test_importing_the_package_does_not_import_the_deprecated_alias():
    code = "import sys, py_vollib_vectorized; print('py_vollib' in sys.modules)"
    assert FreshInterpreter.output(code) == "False"


@pytest.mark.parametrize("package", PatchedPackage.names)
class TestThePatchCanBeTakenBack:
    """Other code of the same process may need the scalar functions of vollib, which return a float."""

    @staticmethod
    def functions(package, model):
        """Every patched function of `model`, with the scalar function that vollib defines for it."""
        upstream = UpstreamReference
        yield PatchedPackage.module(package, model), model, upstream.price_functions[model]
        implied_volatility = PatchedPackage.module(package, f"{model}.implied_volatility")
        yield implied_volatility, "implied_volatility", upstream.implied_volatility_functions[model]
        numerical = PatchedPackage.module(package, f"{model}.greeks.numerical")
        for greek in upstream.greek_names:
            yield numerical, greek, upstream.greek_functions[model][greek]

    @pytest.mark.parametrize("model", UpstreamReference.model_names)
    def test_unpatch_puts_the_scalar_functions_back_and_patch_replaces_them_again(self, package, model):
        try:
            py_vollib_vectorized.unpatch_vollib()
            for module, name, scalar in self.functions(package, model):
                assert getattr(module, name) is scalar
            contract = ["c", 100, 90, 0.5, 0.01, 0.2] + ([0.0] if model == "black_scholes_merton" else [])
            assert isinstance(getattr(PatchedPackage.module(package, model), model)(*contract), float)
            py_vollib_vectorized.unpatch_vollib()
            py_vollib_vectorized.patch_vollib()
            py_vollib_vectorized.patch_vollib()
            for module, name, scalar in self.functions(package, model):
                assert isinstance(getattr(module, name), py_vollib_vectorized.repr_partial)
            py_vollib_vectorized.unpatch_vollib()
            for module, name, scalar in self.functions(package, model):
                assert getattr(module, name) is scalar
        finally:
            py_vollib_vectorized.patch_vollib()
        for module, name, scalar in self.functions(package, model):
            assert getattr(module, name) is not scalar

    def test_vectorized_functions_do_not_need_the_patch(self, package, few_contracts, upstream):
        columns = [few_contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        try:
            py_vollib_vectorized.unpatch_vollib()
            prices = py_vollib_vectorized.vectorized_black_scholes(*columns, return_as="numpy")
        finally:
            py_vollib_vectorized.patch_vollib()
        assert_allclose(prices, upstream.prices("black_scholes", few_contracts), rtol=1e-10)


class TestPatchOnImport:
    scalar_call = "vollib.black_scholes.black_scholes('c', 100, 90, 0.5, 0.01, 0.2)"
    code = (
        "import vollib.black_scholes, py_vollib_vectorized as pvv; "
        f"print(isinstance({scalar_call}, float)); "
        "print(type(pvv.vectorized_black_scholes('c', 100, 90, 0.5, 0.01, 0.2)).__name__); "
        f"pvv.patch_vollib(); print(isinstance({scalar_call}, float))"
    )

    @pytest.mark.parametrize("value", ["0", "false", "No", " OFF "])
    def test_environment_variable_keeps_vollib_as_it_is(self, value):
        output = FreshInterpreter.output(self.code, PY_VOLLIB_VECTORIZED_PATCH_VOLLIB=value)
        assert output.split() == ["True", "DataFrame", "False"]

    @pytest.mark.parametrize("value", ["1", "true", ""])
    def test_other_values_patch_as_without_the_variable(self, value):
        output = FreshInterpreter.output(self.code, PY_VOLLIB_VECTORIZED_PATCH_VOLLIB=value)
        assert output.split() == ["False", "DataFrame", "False"]
        assert FreshInterpreter.output(self.code).split() == ["False", "DataFrame", "False"]
