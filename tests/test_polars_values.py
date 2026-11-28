import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

pytest.importorskip("polars")

from tests.pandas_calls import VectorizedCalls
from tests.polars_calls import PolarsCalls
from tests.reference import ContractGrid, UpstreamReference


class OptionPrices:
    """Prices to invert: the model price of each contract, and prices below and above it that reach its bounds."""

    factors = (1.0, 0.25, 0.999, 1.001, 4.0)

    @classmethod
    def around_the_model_price(cls, model, contracts):
        return VectorizedCalls.prices(model, contracts) * np.resize(cls.factors, len(contracts))


@pytest.fixture(scope="module")
def branches():
    return ContractGrid.branches()


@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestSameNumbersAsThePandasApi:
    """
    The compiled kernels are a port of the numba kernels behind the pandas API and take the same steps in
    the same order. On the same contracts both return the same floating point numbers, and NaN and
    infinity for the same contracts.
    """

    def test_prices(self, model, branches):
        actual = PolarsCalls.values(PolarsCalls.frame(branches), PolarsCalls.price(model))
        assert np.isfinite(actual).all()
        assert_array_equal(actual, VectorizedCalls.prices(model, branches))

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_single_greek(self, model, greek, branches):
        actual = PolarsCalls.values(PolarsCalls.frame(branches), PolarsCalls.greek(model, greek))
        assert np.isfinite(actual).mean() > 0.9
        assert_array_equal(actual, VectorizedCalls.greek(model, greek, branches))

    def test_vega_of_volatilities_below_one_point_and_around_them(self, model):
        contracts = ContractGrid.low_volatilities()
        frame = PolarsCalls.frame(contracts)
        expected = VectorizedCalls.greek(model, "vega", contracts)
        assert 0.8 < np.isfinite(expected).mean() < 1.0
        assert_array_equal(PolarsCalls.values(frame, PolarsCalls.greek(model, "vega")), expected)
        together = frame.select(PolarsCalls.all_greeks(model)).unnest("greeks")
        assert_array_equal(together["vega"].to_numpy(), expected)

    def test_all_greeks(self, model, branches):
        together = PolarsCalls.frame(branches).select(PolarsCalls.all_greeks(model)).unnest("greeks")
        expected = VectorizedCalls.all_greeks(model, branches)
        assert together.columns == list(expected)
        for greek in UpstreamReference.greek_names:
            assert_array_equal(together[greek].to_numpy(), expected[greek])

    def test_implied_volatilities_without_discounting(self, model):
        contracts = ContractGrid.branches(r=0.0, q=0.0)
        prices = OptionPrices.around_the_model_price(model, contracts)
        expected = VectorizedCalls.implied_volatilities(model, contracts, prices, on_error="ignore")
        actual = PolarsCalls.values(PolarsCalls.frame(contracts, price=prices), PolarsCalls.implied_volatility(model))
        assert 0.2 < np.isnan(expected).mean() < 0.8
        assert_array_equal(actual, expected)

    def test_an_implied_volatility_that_the_pandas_api_gives_as_nan_is_null(self, model, branches):
        prices = OptionPrices.around_the_model_price(model, branches)
        expected = VectorizedCalls.implied_volatilities(model, branches, prices, on_error="ignore")
        frame = PolarsCalls.frame(branches, price=prices)
        volatilities = frame.select(PolarsCalls.implied_volatility(model)).to_series()
        assert 0.2 < np.isnan(expected).mean() < 0.8
        assert_array_equal(volatilities.is_null().to_numpy(), np.isnan(expected))
        assert volatilities.is_nan().sum() == 0

    def test_implied_volatilities_with_discounting(self, model, branches):
        prices = OptionPrices.around_the_model_price(model, branches)
        expected = VectorizedCalls.implied_volatilities(model, branches, prices, on_error="ignore")
        actual = PolarsCalls.values(PolarsCalls.frame(branches, price=prices), PolarsCalls.implied_volatility(model))
        assert_array_equal(np.isnan(actual), np.isnan(expected))
        assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestAgainstScalarVollib:
    """The scalar functions of vollib, captured before they are patched, are a reference this package does not contain."""

    def test_prices(self, model, contracts, upstream):
        actual = PolarsCalls.values(PolarsCalls.frame(contracts), PolarsCalls.price(model))
        assert_allclose(actual, upstream.prices(model, contracts), rtol=1e-10, atol=1e-10)

    def test_implied_volatility_recovers_sigma_like_vollib(self, model, contracts, upstream):
        prices = upstream.prices(model, contracts)
        actual = PolarsCalls.values(PolarsCalls.frame(contracts, price=prices), PolarsCalls.implied_volatility(model))
        assert_allclose(actual, upstream.implied_volatilities(model, contracts, prices), rtol=1e-8, atol=1e-10)
        assert_allclose(actual, contracts["sigma"], rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_single_greek(self, model, greek, contracts, upstream):
        actual = PolarsCalls.values(PolarsCalls.frame(contracts), PolarsCalls.greek(model, greek))
        assert_allclose(actual, upstream.greeks(model, greek, contracts), rtol=1e-6, atol=1e-7)

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_single_greek_within_a_day_of_expiry(self, model, greek, upstream):
        contracts = ContractGrid.with_times([0.0005, 1.0 / 365.0, 0.004])
        actual = PolarsCalls.values(PolarsCalls.frame(contracts), PolarsCalls.greek(model, greek))
        assert_allclose(actual, upstream.greeks(model, greek, contracts), rtol=1e-6, atol=1e-7)

    def test_theta_with_more_than_a_day_left_is_the_numerical_theta_of_vollib(self, model, contracts, upstream):
        assert contracts["t"].min() > 1.0 / 365.0
        actual = PolarsCalls.values(PolarsCalls.frame(contracts), PolarsCalls.greek(model, "theta"))
        assert_allclose(actual, upstream.numerical_greeks(model, "theta", contracts), rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize("greek", ["delta", "gamma", "rho", "vega"])
    def test_single_greek_at_expiry_matches_the_numerical_greeks_of_vollib(self, model, greek, upstream):
        contracts = ContractGrid.with_times([0.0])
        actual = PolarsCalls.values(PolarsCalls.frame(contracts), PolarsCalls.greek(model, greek))
        assert_allclose(actual, upstream.numerical_greeks(model, greek, contracts), rtol=1e-9, atol=1e-9)

    def test_theta_at_expiry_is_zero(self, model):
        frame = PolarsCalls.frame(ContractGrid.with_times([0.0]))
        assert_array_equal(PolarsCalls.values(frame, PolarsCalls.greek(model, "theta")), np.zeros(frame.height))
        together = frame.select(PolarsCalls.all_greeks(model)).unnest("greeks")
        assert_array_equal(together["theta"].to_numpy(), np.zeros(frame.height))
