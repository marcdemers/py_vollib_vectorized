import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.reference import ContractGrid, UpstreamReference

import py_vollib_vectorized
from py_vollib_vectorized import get_all_greeks, vectorized_implied_volatility, vectorized_implied_volatility_black


class VectorizedCalls:
    """Calls the vectorized API with the contract columns each pricing model needs."""

    price_functions = {
        "black": py_vollib_vectorized.vectorized_black,
        "black_scholes": py_vollib_vectorized.vectorized_black_scholes,
        "black_scholes_merton": py_vollib_vectorized.vectorized_black_scholes_merton,
    }

    @staticmethod
    def dividend(model, contracts):
        return contracts["q"] if model == "black_scholes_merton" else None

    @classmethod
    def prices(cls, model, contracts):
        arguments = [contracts[column] for column in ("flag", "S", "K", "t", "r", "sigma")]
        if model == "black_scholes_merton":
            arguments.append(contracts["q"])
        return cls.price_functions[model](*arguments, return_as="numpy")

    @classmethod
    def implied_volatilities(cls, model, contracts, prices):
        if model == "black":
            return vectorized_implied_volatility_black(
                prices, contracts["S"], contracts["K"], contracts["r"], contracts["t"], contracts["flag"],
                return_as="numpy",
            )
        return vectorized_implied_volatility(
            prices, contracts["S"], contracts["K"], contracts["t"], contracts["r"], contracts["flag"],
            q=cls.dividend(model, contracts), model=model, return_as="numpy",
        )

    @classmethod
    def greek(cls, model, name, contracts):
        function = getattr(py_vollib_vectorized, f"vectorized_{name}")
        return function(
            contracts["flag"], contracts["S"], contracts["K"], contracts["t"], contracts["r"], contracts["sigma"],
            cls.dividend(model, contracts), model=model, return_as="numpy",
        )

    @classmethod
    def all_greeks(cls, model, contracts):
        return get_all_greeks(
            contracts["flag"], contracts["S"], contracts["K"], contracts["t"], contracts["r"], contracts["sigma"],
            cls.dividend(model, contracts), model=model, return_as="dict",
        )


@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestParityWithScalarVollib:
    def test_reference_functions_are_the_scalar_originals(self, model, upstream):
        price = upstream.price_functions[model]("c", 100.0, 100.0, 0.5, 0.01, 0.2, *([0.0] if model.endswith("merton") else []))
        assert isinstance(price, float)

    def test_prices(self, model, contracts, upstream):
        assert_allclose(VectorizedCalls.prices(model, contracts), upstream.prices(model, contracts), rtol=1e-10, atol=1e-10)

    def test_prices_at_expiry_are_the_intrinsic_values(self, model, upstream):
        contracts = ContractGrid.with_times([0.0])
        actual = VectorizedCalls.prices(model, contracts)
        assert_allclose(actual, upstream.prices(model, contracts), rtol=1e-12, atol=1e-12)
        assert_allclose(actual, [10.0, 0.0, 0.0, 0.0, 0.0, 15.0], rtol=1e-12, atol=1e-12)

    def test_implied_volatility_recovers_sigma_like_vollib(self, model, contracts, upstream):
        prices = upstream.prices(model, contracts)
        expected = upstream.implied_volatilities(model, contracts, prices)
        actual = VectorizedCalls.implied_volatilities(model, contracts, prices)
        assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
        assert_allclose(actual, contracts["sigma"], rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_single_greek(self, model, greek, contracts, upstream):
        assert_allclose(
            VectorizedCalls.greek(model, greek, contracts), upstream.greeks(model, greek, contracts), rtol=1e-6, atol=1e-7
        )

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_single_greek_within_a_day_of_expiry(self, model, greek, upstream):
        contracts = ContractGrid.with_times([0.0005, 1.0 / 365.0, 0.004])
        assert_allclose(
            VectorizedCalls.greek(model, greek, contracts), upstream.greeks(model, greek, contracts), rtol=1e-6, atol=1e-7
        )

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_single_greek_at_expiry_matches_the_numerical_greeks_of_vollib(self, model, greek, upstream):
        contracts = ContractGrid.with_times([0.0])
        assert_allclose(
            VectorizedCalls.greek(model, greek, contracts), upstream.numerical_greeks(model, greek, contracts),
            rtol=1e-9, atol=1e-9,
        )

    def test_get_all_greeks_matches_the_single_greek_functions(self, model, contracts):
        everything = VectorizedCalls.all_greeks(model, contracts)
        assert list(everything) == ["delta", "gamma", "theta", "rho", "vega"]
        for greek in UpstreamReference.greek_names:
            assert isinstance(everything[greek], np.ndarray)
            np.testing.assert_array_equal(everything[greek], VectorizedCalls.greek(model, greek, contracts))
