import importlib
import inspect
import os
import subprocess
import sys
import warnings

import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import py_vollib_vectorized
from py_vollib_vectorized import VollibPatch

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


class TestPatchedFunctionsTakeTheArgumentNamesOfVollib:
    """
    Code written for vollib can pass the arguments by the names that vollib gives them. vollib calls the
    underlying price of the Black model `F`, and the price of its implied volatility `discounted_option_price`.
    """

    contract = {"flag": "c", "S": 100.0, "F": 100.0, "K": 95.0, "t": 0.5, "r": 0.02, "sigma": 0.25, "q": 0.01}

    @staticmethod
    def scalar(module_name, name, upstream):
        """The model of a patched function and the scalar function of vollib that it replaces."""
        model = module_name.split(".")[1]
        if module_name.endswith(".implied_volatility"):
            return model, upstream.implied_volatility_functions[model]
        if module_name.endswith(".numerical"):
            return model, upstream.greek_functions[model][name]
        return model, upstream.price_functions[model]

    @classmethod
    def arguments(cls, model, scalar, upstream):
        """Every argument of `scalar`, a function of vollib, under the name that it has there."""
        values = dict(cls.contract)
        pricing = [values[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        if model == "black_scholes_merton":
            pricing.append(values["q"])
        values["price"] = values["discounted_option_price"] = upstream.price_functions[model](*pricing)
        return {name: values[name] for name in inspect.signature(scalar).parameters}

    @pytest.mark.parametrize("package", PatchedPackage.names)
    @pytest.mark.parametrize("module_name, name", [replacement[:2] for replacement in VollibPatch.replacements()])
    def test_every_argument_by_its_name_in_vollib(self, package, module_name, name, upstream):
        """
        The patched function returns the value of the scalar function it replaced, called with the same keyword
        arguments. A greek is compared to the value this package documents, which moves the underlying price and
        the volatility by its own steps, from the scalar prices of vollib.
        """
        model, scalar = self.scalar(module_name, name, upstream)
        assert VollibPatch.scalar_functions[module_name, name] is scalar
        arguments = self.arguments(model, scalar, upstream)
        patched = getattr(PatchedPackage.module(package, module_name.removeprefix("vollib.")), name)
        assert set(arguments) <= set(inspect.signature(patched).parameters)
        values = patched(**arguments, return_as="numpy")
        if module_name.endswith(".numerical"):
            expected = upstream.greeks(model, name, pd.DataFrame([self.contract]))
        else:
            expected = [scalar(**arguments)]
        assert values.shape == (1,)
        assert_allclose(values, expected, rtol=1e-9)

    @pytest.mark.parametrize("package", PatchedPackage.names)
    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_black_greek_with_the_underlying_price_named_f(self, package, greek):
        function = getattr(PatchedPackage.module(package, "black.greeks.numerical"), greek)
        by_name = function(flag="c", F=100.0, K=95.0, t=0.5, r=0.02, sigma=0.25, return_as="numpy")
        assert_array_equal(by_name, function("c", 100.0, 95.0, 0.5, 0.02, 0.25, return_as="numpy"))
        assert f"<{greek}(flag, F, K, t, r, sigma" in repr(function)
        assert list(inspect.signature(function).parameters)[:6] == ["flag", "F", "K", "t", "r", "sigma"]

    @pytest.mark.parametrize("package", PatchedPackage.names)
    def test_black_implied_volatility_with_the_price_named_discounted_option_price(self, package, upstream):
        function = PatchedPackage.module(package, "black.implied_volatility").implied_volatility
        price = upstream.price_functions["black"]("c", 100.0, 95.0, 0.5, 0.02, 0.25)
        value = function(discounted_option_price=price, F=100.0, K=95.0, r=0.02, t=0.5, flag="c", return_as="numpy")
        assert_allclose(value, [0.25], rtol=1e-9)
        assert "<implied_volatility_black(discounted_option_price, F, K, r, t, flag" in repr(function)
        assert list(inspect.signature(function).parameters)[:6] == ["discounted_option_price", "F", "K", "r", "t", "flag"]

    def test_an_argument_under_both_names_raises_type_error(self):
        function = PatchedPackage.module("vollib", "black.greeks.numerical").delta
        with pytest.raises(TypeError):
            function(flag="c", F=100.0, S=100.0, K=95.0, t=0.5, r=0.02, sigma=0.25)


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
