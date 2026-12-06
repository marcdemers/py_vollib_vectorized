import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from vollib.black_scholes.greeks import analytical

import py_vollib_vectorized
from py_vollib_vectorized import get_all_greeks, vectorized_delta, vectorized_gamma, vectorized_rho, vectorized_theta, \
    vectorized_vega

from tests.pandas_calls import VectorizedCalls
from tests.reference import ClosedForm, ContractGrid, UpstreamReference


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


@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestVegaMovesTheVolatilityByAShareOfItself:
    """
    Vega is the change of the price for one volatility point (0.01). vollib takes it from the prices one
    point above and one point below the volatility. A volatility below one point cannot fall by one point:
    vollib prices at a negative volatility, which gives the intrinsic value. Above one point, a move of one
    point is still too wide away from the money and at low volatilities. The volatility moves by 1/4096 of
    itself instead, and the difference of the prices is scaled to one point.
    """

    one_point = 0.01

    @classmethod
    def contracts(cls, volatilities):
        """Calls and puts up to four standard deviations of the price at expiration away from the forward."""
        rows = [
            {"flag": flag, "S": S, "K": S * np.exp((r - q) * t - deviations * sigma * np.sqrt(t)), "t": t, "r": r,
             "sigma": sigma, "q": q}
            for sigma in volatilities
            for S in (0.8, 100.0, 5000.0)
            for t in (1.0 / 365.0, 0.25, 0.63, 2.0)
            for r, q in ((0.0, 0.0), (0.05, 0.02))
            for deviations in (-4.0, -2.5, -1.0, -0.2, 0.0, 0.3, 1.5, 3.0, 4.0)
            for flag in ("c", "p")
        ]
        return pd.DataFrame(rows)

    @staticmethod
    def carried(model, contracts):
        """The contracts with the dividend yield that makes the forward of `model` the one their strikes are set around."""
        dividend = {"black": contracts["r"], "black_scholes": 0.0 * contracts["r"], "black_scholes_merton": contracts["q"]}
        return contracts.assign(K=contracts["K"] * np.exp((contracts["q"] - dividend[model]) * contracts["t"]))

    @pytest.mark.parametrize(
        "volatilities",
        [(0.0001, 0.001, 0.005, 0.00923, np.nextafter(0.01, 0.0)),
         (0.01, np.nextafter(0.01, 1.0), 0.0105, 0.02, 0.05, 0.15, 0.4, 1.0)],
        ids=["below one point", "from one point up"],
    )
    def test_vega_is_the_derivative_of_the_price(self, model, volatilities):
        contracts = self.carried(model, self.contracts(volatilities))
        expected = ClosedForm.vega(model, contracts)
        assert (expected > 1e-9 * contracts["S"]).all()
        assert_allclose(VectorizedCalls.greek(model, "vega", contracts), expected, rtol=1e-5, atol=0.0)
        assert_allclose(VectorizedCalls.all_greeks(model, contracts)["vega"], expected, rtol=1e-5, atol=0.0)

    def test_vega_is_the_derivative_of_the_price_at_the_edges(self, model):
        """
        Negative interest rates, expirations from about an hour to 30 years, and volatilities up to 1000%, with
        strikes from 1/148 to 148 times the underlying price. Far from the money the price is nearly its
        intrinsic value or nearly its maximum, and vega is a small difference of two such prices, so it is
        compared to the underlying price there.
        """
        rows = [
            {"flag": flag, "S": S, "K": S * np.exp(np.clip((r - q) * t - deviations * sigma * np.sqrt(t), -5.0, 5.0)),
             "t": t, "r": r, "sigma": sigma, "q": q}
            for sigma in (0.005, 0.05, 0.3, 3.0, 10.0)
            for S in (0.8, 100.0, 5000.0)
            for t in (1e-4, 0.25, 30.0)
            for r, q in ((-0.01, 0.0), (-0.005, 0.01), (0.0, 0.0), (0.05, 0.02))
            for deviations in (-4.0, -1.0, 0.0, 1.5, 4.0)
            for flag in ("c", "p")
        ]
        contracts = self.carried(model, pd.DataFrame(rows))
        expected = ClosedForm.vega(model, contracts) / contracts["S"]
        for vegas in (VectorizedCalls.greek(model, "vega", contracts),
                      VectorizedCalls.all_greeks(model, contracts)["vega"]):
            assert_allclose(vegas / contracts["S"], expected, rtol=1e-5, atol=1e-10)

    def test_vega_does_not_jump_at_one_point(self, model):
        """
        Below one point the volatility moved by a share of itself, from one point up by one point. For a call
        struck at 102 on an underlying at 100, with 3 months to expiration and no interest rate, vega was
        7.9e-05 just below a volatility of 0.01 and 4.5e-03, 57 times as much, at 0.01.
        """
        volatilities = (np.nextafter(self.one_point, 0.0), self.one_point, np.nextafter(self.one_point, 1.0))
        vegas = VectorizedCalls.greek(model, "vega", self.carried(model, self.contracts(volatilities))).reshape(3, -1)
        assert_allclose(vegas[1], vegas[0], rtol=1e-6, atol=0.0)
        assert_allclose(vegas[2], vegas[1], rtol=1e-6, atol=0.0)
        call = VectorizedCalls.greek(model, "vega", pd.DataFrame(
            {"flag": "c", "S": 100.0, "K": 102.0, "t": 0.25, "r": 0.0, "sigma": volatilities[:2], "q": 0.0}))
        assert_allclose(call, [7.90786e-05, 7.90786e-05], rtol=1e-5)

    def test_the_numerical_vega_of_vollib_is_far_from_it(self, model, upstream):
        contracts = self.carried(model, self.contracts((0.001, 0.005, 0.00923)))
        expected = ClosedForm.vega(model, contracts)
        errors = np.abs(upstream.numerical_greeks(model, "vega", contracts) - expected) / expected
        assert np.median(errors) > 0.2
        assert errors.max() > 100.0

    def test_the_numerical_vega_of_vollib_is_off_from_one_point_up_too(self, model, upstream):
        """A move of one point is wide for low volatilities and for strikes away from the money."""
        contracts = self.carried(model, self.contracts((self.one_point, 0.02, 0.05, 0.15)))
        expected = ClosedForm.vega(model, contracts)
        errors = np.abs(upstream.numerical_greeks(model, "vega", contracts) - expected) / expected
        assert np.median(errors) > 0.01
        assert errors.max() > 10.0
        assert_allclose(VectorizedCalls.greek(model, "vega", contracts), expected, rtol=1e-5, atol=0.0)

    def test_no_and_negative_volatility_keep_the_move_of_one_point(self, model, upstream):
        contracts = self.carried(model, self.contracts((0.0, -0.005, -0.5)))
        vegas = VectorizedCalls.greek(model, "vega", contracts)
        assert np.isfinite(vegas).all()
        assert_allclose(vegas, upstream.numerical_greeks(model, "vega", contracts), rtol=1e-8, atol=1e-11)

    def test_the_smallest_volatilities_give_a_number(self, model):
        contracts = self.carried(model, self.contracts((5e-324, 1e-310, 1e-300, 1e-100)))
        vegas = VectorizedCalls.greek(model, "vega", contracts)
        assert np.isfinite(vegas).all()
        assert (vegas >= 0.0).all()

    def test_a_missing_volatility_is_a_missing_vega(self, model):
        contracts = self.carried(model, self.contracts((np.nan,)))
        assert np.isnan(VectorizedCalls.greek(model, "vega", contracts)).all()


class TestVegaOfAContractOfTheEvaluation:
    """
    A call on SGOV from the evaluation on real data, 230 days from expiration, with an implied volatility
    of 0.92%. The vega of one point up and one point down was 159% above the vega of its pricing model.
    """

    contract = pd.DataFrame(
        {"flag": ["c"], "S": [100.73], "K": [99.0], "t": [230.0 / 365.0], "r": [0.0423964014], "sigma": [0.00923],
         "q": [0.0421769484]}
    )
    model = "black_scholes_merton"

    def test_the_numerical_vega_of_vollib_is_more_than_twice_the_vega_of_the_model(self, upstream):
        expected = ClosedForm.vega(self.model, self.contract)
        assert_allclose(expected, [0.018], rtol=3e-2)
        assert_allclose(upstream.numerical_greeks(self.model, "vega", self.contract) / expected, [2.59], rtol=3e-2)

    def test_vega_is_the_vega_of_the_model(self):
        expected = ClosedForm.vega(self.model, self.contract)
        columns = [self.contract[name] for name in ("flag", "S", "K", "t", "r", "sigma", "q")]
        assert_allclose(vectorized_vega(*columns, model=self.model, return_as="numpy"), expected, rtol=1e-6)

    def test_half_the_volatility_would_be_too_wide_a_move(self, upstream):
        price = upstream.price_functions[self.model]
        flag, S, K, t, r, sigma, q = self.contract.iloc[0]
        half = (price(flag, S, K, t, r, 1.5 * sigma, q) - price(flag, S, K, t, r, 0.5 * sigma, q)) / sigma * 0.01
        assert_allclose(half / ClosedForm.vega(self.model, self.contract), [1.53], rtol=3e-2)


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
