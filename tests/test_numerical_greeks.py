import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from py_vollib_vectorized import get_all_greeks, vectorized_delta, vectorized_rho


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
