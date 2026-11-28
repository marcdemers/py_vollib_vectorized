import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.reference import ContractGrid, UpstreamReference
from tests.pandas_calls import VectorizedCalls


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

    def test_theta_with_more_than_a_day_left_is_the_numerical_theta_of_vollib(self, model, contracts, upstream):
        assert contracts["t"].min() > 1.0 / 365.0
        assert_allclose(
            VectorizedCalls.greek(model, "theta", contracts), upstream.numerical_greeks(model, "theta", contracts),
            rtol=1e-9, atol=1e-12,
        )

    @pytest.mark.parametrize("greek", ["delta", "gamma", "rho", "vega"])
    def test_single_greek_at_expiry_matches_the_numerical_greeks_of_vollib(self, model, greek, upstream):
        contracts = ContractGrid.with_times([0.0])
        assert_allclose(
            VectorizedCalls.greek(model, greek, contracts), upstream.numerical_greeks(model, greek, contracts),
            rtol=1e-9, atol=1e-9,
        )

    def test_theta_at_expiry_is_zero_where_the_numerical_theta_of_vollib_is_positive(self, model, upstream):
        contracts = ContractGrid.with_times([0.0])
        np.testing.assert_array_equal(VectorizedCalls.greek(model, "theta", contracts), np.zeros(len(contracts)))
        assert upstream.numerical_greeks(model, "theta", contracts).max() > 0.01

    def test_get_all_greeks_matches_the_single_greek_functions(self, model, contracts):
        everything = VectorizedCalls.all_greeks(model, contracts)
        assert list(everything) == ["delta", "gamma", "theta", "rho", "vega"]
        for greek in UpstreamReference.greek_names:
            assert isinstance(everything[greek], np.ndarray)
            np.testing.assert_array_equal(everything[greek], VectorizedCalls.greek(model, greek, contracts))
