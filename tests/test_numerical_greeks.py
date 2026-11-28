import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from vollib.black_scholes.greeks import analytical

import py_vollib_vectorized
from py_vollib_vectorized import get_all_greeks, vectorized_delta, vectorized_gamma, vectorized_rho, vectorized_theta

from tests.pandas_calls import VectorizedCalls
from tests.reference import ContractGrid, UpstreamReference


class TestBlackModel:
    def test_delta_from_one_element_lists(self, upstream):
        """The call reported in issue #28."""
        delta = vectorized_delta([1], [100], [100], [0.2], [0.02], [0.2], model="black", return_as="numpy")
        black = upstream.price_functions["black"]
        expected = (black("c", 100.01, 100, 0.2, 0.02, 0.2) - black("c", 99.99, 100, 0.2, 0.02, 0.2)) / 0.02
        assert_allclose(delta, [expected], rtol=1e-9)

    def test_greeks_discount_the_forward_instead_of_growing_the_spot(self):
        """With r > 0 the Black delta of a deep in the money call is exp(-r t), not 1."""
        delta = vectorized_delta("c", 100.0, 1.0, 2.0, 0.05, 0.2, model="black", return_as="numpy")
        assert_allclose(delta, [np.exp(-0.05 * 2.0)], rtol=1e-9)
        everything = get_all_greeks("c", 100.0, 1.0, 2.0, 0.05, 0.2, model="black", return_as="dict")
        assert_allclose(everything["delta"], delta, rtol=0, atol=0)


class TestUnderlyingPricesBelowOne:
    """
    Delta and gamma move an underlying price below 1 by 1% of itself instead of by 0.01.
    A move of 0.01 is a large share of such a price, and makes a price of at most 0.01 zero or negative.
    """

    contracts = pd.DataFrame(
        {
            "flag": ["p", "c", "p", "c", "c", "p", "c", "p"],
            "S": [0.0004, 0.005, 0.005, 0.01, 0.02, 0.05, 0.5, 0.9],
            "K": [0.0005, 0.006, 0.006, 0.009, 0.021, 0.045, 0.55, 0.8],
            "t": 0.5,
            "r": 0.01,
            "sigma": 0.4,
            "q": 0.02,
        }
    )

    @pytest.mark.parametrize("model", UpstreamReference.model_names)
    @pytest.mark.parametrize("greek", ["delta", "gamma"])
    def test_greek_is_the_numerical_greek_of_vollib(self, model, greek, upstream):
        function = getattr(py_vollib_vectorized, f"vectorized_{greek}")
        columns = [self.contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        dividend = self.contracts["q"] if model == "black_scholes_merton" else None
        values = function(*columns, dividend, model=model, return_as="numpy")
        assert np.isfinite(values).all()
        assert_allclose(values, upstream.numerical_greeks(model, greek, self.contracts), rtol=1e-6)
        assert_allclose(values, upstream.spot_finite_differences(model, greek, self.contracts), rtol=1e-6)

    @pytest.mark.parametrize("S, K", [(0.005, 0.006), (0.02, 0.021), (0.07, 0.06), (0.5, 0.55)])
    @pytest.mark.parametrize("flag", ["c", "p"])
    def test_delta_and_gamma_approximate_the_analytical_greeks(self, flag, S, K):
        contract = (flag, S, K, 0.5, 0.01, 0.4)
        delta = vectorized_delta(*contract, return_as="numpy")
        gamma = vectorized_gamma(*contract, return_as="numpy")
        assert_allclose(delta, [analytical.delta(*contract)], atol=1e-4)
        assert_allclose(gamma, [analytical.gamma(*contract)], rtol=1e-3)


class TestUnderlyingPricesFromOne:
    """Delta and gamma move an underlying price of 1 or more by 0.01, whatever the price."""

    contracts = pd.DataFrame(
        {
            "flag": ["c", "p", "c", "p", "c"],
            "S": [1.0, 1.5, 12.0, 330.5, 4200.0],
            "K": [1.1, 1.4, 12.5, 320.0, 4300.0],
            "t": 0.5,
            "r": 0.01,
            "sigma": 0.4,
            "q": 0.02,
        }
    )

    @pytest.mark.parametrize("model", UpstreamReference.model_names)
    @pytest.mark.parametrize("greek", ["delta", "gamma"])
    def test_greek_is_a_finite_difference_for_a_move_of_one_cent(self, model, greek, upstream):
        function = getattr(py_vollib_vectorized, f"vectorized_{greek}")
        columns = [self.contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        dividend = self.contracts["q"] if model == "black_scholes_merton" else None
        values = function(*columns, dividend, model=model, return_as="numpy")
        expected = []
        for contract in self.contracts.itertuples():
            up, middle, down = (upstream.price(model, contract, S=contract.S + shift) for shift in (0.01, 0.0, -0.01))
            expected.append((up - down) / 0.02 if greek == "delta" else (up - 2.0 * middle + down) / 0.0001)
        assert_allclose(values, expected, rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("flag", ["c", "p"])
    def test_delta_and_gamma_approximate_the_analytical_greeks(self, flag):
        contract = (flag, 330.5, 320.0, 0.5, 0.01, 0.2)
        delta = vectorized_delta(*contract, return_as="numpy")
        gamma = vectorized_gamma(*contract, return_as="numpy")
        assert_allclose(delta, [analytical.delta(*contract)], rtol=0, atol=1e-7)
        assert_allclose(gamma, [analytical.gamma(*contract)], rtol=1e-6)


@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestThetaWithinADayOfExpiration:
    """
    Theta is the change of the price over one day. With at most one day left it is the change down to
    expiration: the price that is left at expiration minus the price now, which is 0 at expiration.
    vollib stops 0.00001 years before expiration, so its theta is the time value of that moment, a
    positive number, at expiration and just before it.
    """

    day = 1.0 / 365.0

    def test_theta_is_zero_at_expiration(self, model):
        contracts = ContractGrid.with_times([0.0])
        np.testing.assert_array_equal(VectorizedCalls.greek(model, "theta", contracts), np.zeros(len(contracts)))
        np.testing.assert_array_equal(VectorizedCalls.all_greeks(model, contracts)["theta"], np.zeros(len(contracts)))

    @pytest.mark.parametrize("t", [1e-12, 1e-9, 1e-6, 1e-5, 0.0005, 0.002, 1.0 / 365.0])
    def test_theta_is_the_change_of_the_price_down_to_expiration(self, model, t, upstream):
        contracts = ContractGrid.with_times([t])
        at_expiration = upstream.prices(model, contracts.assign(t=0.0))
        assert_allclose(at_expiration, [10.0, 0.0, 0.0, 0.0, 0.0, 15.0], rtol=0, atol=1e-12)
        thetas = VectorizedCalls.greek(model, "theta", contracts)
        assert_allclose(thetas, at_expiration - upstream.prices(model, contracts), rtol=1e-9, atol=1e-13)
        at_the_money = (contracts["K"] == 100.0).to_numpy()
        assert (thetas[at_the_money] < 0.0).all()

    def test_theta_does_not_jump_where_one_day_is_left(self, model):
        times = [np.nextafter(self.day, 0.0), self.day, np.nextafter(self.day, 1.0)]
        thetas = VectorizedCalls.greek(model, "theta", ContractGrid.with_times(times)).reshape(3, -1)
        assert_allclose(thetas[0], thetas[1], rtol=0, atol=1e-12)
        assert_allclose(thetas[2], thetas[1], rtol=0, atol=1e-6)

    def test_theta_with_more_than_a_day_left_is_the_change_over_one_day(self, model, upstream):
        contracts = ContractGrid.with_times([np.nextafter(self.day, 1.0), 0.004, 0.02, 0.5])
        a_day_later = upstream.prices(model, contracts.assign(t=contracts["t"] - self.day))
        thetas = VectorizedCalls.greek(model, "theta", contracts)
        assert_allclose(thetas, a_day_later - upstream.prices(model, contracts), rtol=1e-9, atol=1e-13)
        assert_allclose(thetas, upstream.numerical_greeks(model, "theta", contracts), rtol=1e-9, atol=1e-13)


class TestThetaAtTheMoney:
    """The contract of the evaluation on real data: S = K = 100, a volatility of 20% and no interest rate."""

    contract = ("c", 100.0, 100.0)

    def test_theta_was_positive_at_expiration_and_just_before_it(self, upstream):
        theta = upstream.greek_functions["black_scholes"]["theta"]
        assert_allclose(theta(*self.contract, 0.0, 0.0, 0.2), 0.0253, atol=1e-4)
        assert_allclose(theta(*self.contract, 1e-6, 0.0, 0.2), 0.0173, atol=1e-4)

    def test_theta_is_zero_at_expiration_and_the_lost_time_value_just_before_it(self):
        thetas = vectorized_theta(*self.contract, [0.0, 1e-6], 0.0, 0.2, return_as="numpy")
        time_value = py_vollib_vectorized.vectorized_black_scholes(*self.contract, 1e-6, 0.0, 0.2, return_as="numpy")
        assert thetas[0] == 0.0
        assert thetas[1] == -time_value[0]
        assert_allclose(thetas[1], -0.00797885, rtol=1e-6)

    @pytest.mark.parametrize("flag", ["c", "p"])
    def test_theta_of_an_option_at_the_money_forward_is_never_positive(self, flag):
        times = np.concatenate([[0.0], np.geomspace(1e-12, 2.0 / 365.0, 200)])
        thetas = vectorized_theta(flag, 100.0, 100.0, times, 0.0, 0.2, return_as="numpy")
        assert thetas[0] == 0.0
        assert (thetas[1:] < 0.0).all()


class TestBlackScholesMerton:
    def test_rho_broadcasts_a_scalar_dividend_yield(self, upstream):
        contracts = pd.DataFrame(
            {"flag": ["c", "p"], "S": 100.0, "K": [90.0, 95.0], "t": [0.5, 0.75], "r": [0.02, 0.04], "sigma": [0.2, 0.3], "q": 0.03}
        )
        rho = vectorized_rho(
            contracts["flag"], contracts["S"], contracts["K"], contracts["t"], contracts["r"], contracts["sigma"], 0.03,
            model="black_scholes_merton", return_as="numpy",
        )
        assert_allclose(rho, upstream.numerical_greeks("black_scholes_merton", "rho", contracts), rtol=1e-6)

    def test_dividend_yield_broadcasts_against_scalar_inputs(self, upstream):
        yields = [0.0, 0.02, 0.05]
        contracts = pd.DataFrame({"flag": "c", "S": 100.0, "K": 95.0, "t": 0.5, "r": 0.01, "sigma": 0.2, "q": yields})
        everything = get_all_greeks("c", 100.0, 95.0, 0.5, 0.01, 0.2, yields, model="black_scholes_merton", return_as="dict")
        for name, values in everything.items():
            assert_allclose(values, upstream.greeks("black_scholes_merton", name, contracts), rtol=1e-6, atol=1e-9)

    def test_dividend_yield_is_required(self):
        with pytest.raises(ValueError, match="`q`"):
            vectorized_delta("c", 100.0, 95.0, 0.5, 0.01, 0.2, model="black_scholes_merton")


def test_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="Model must be one of"):
        vectorized_delta("c", 100.0, 95.0, 0.5, 0.01, 0.2, model="bachelier")
    with pytest.raises(ValueError, match="Model must be one of"):
        get_all_greeks("c", 100.0, 95.0, 0.5, 0.01, 0.2, model="bachelier")
