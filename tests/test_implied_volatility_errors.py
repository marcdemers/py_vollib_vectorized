import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from vollib.helpers.exceptions import PriceIsAboveMaximum, PriceIsBelowIntrinsic

from py_vollib_vectorized import vectorized_implied_volatility, vectorized_implied_volatility_black


class TestPricesOutsideTheNoArbitrageBounds:
    """A call on S=100 struck at 80: 1.0 is below its intrinsic value and 150.0 is above the underlying price."""

    below, valid, above = 1.0, 21.5, 150.0
    contract = dict(S=100.0, K=80.0, t=0.5, r=0.01, flag="c")

    def implied_volatility(self, prices, on_error):
        return vectorized_implied_volatility(prices, **self.contract, on_error=on_error, return_as="numpy")

    def expected_valid(self, upstream):
        return upstream.implied_volatility_functions["black_scholes"](self.valid, 100.0, 80.0, 0.5, 0.01, "c")

    def test_ignore_returns_nan_without_warning(self, upstream):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            values = self.implied_volatility([self.below, self.valid, self.above], "ignore")
        assert np.isnan(values[[0, 2]]).all()
        assert_allclose(values[1], self.expected_valid(upstream), rtol=1e-10)

    def test_warn_names_the_rows_and_returns_nan(self, upstream):
        with pytest.warns(UserWarning) as caught:
            values = self.implied_volatility([self.below, self.valid, self.above], "warn")
        messages = sorted(str(warning.message) for warning in caught)
        assert messages == [
            "Found Above Maximum Price contracts at index [2]",
            "Found Below Intrinsic contracts at index [0]",
        ]
        assert np.isnan(values[[0, 2]]).all()
        assert_allclose(values[1], self.expected_valid(upstream), rtol=1e-10)

    def test_raise_below_intrinsic(self):
        with pytest.raises(PriceIsBelowIntrinsic):
            self.implied_volatility([self.valid, self.below], "raise")

    def test_raise_above_maximum(self):
        with pytest.raises(PriceIsAboveMaximum):
            self.implied_volatility([self.above, self.valid], "raise")

    def test_raise_returns_values_when_every_price_is_valid(self, upstream):
        values = self.implied_volatility([self.valid], "raise")
        assert_allclose(values, [self.expected_valid(upstream)], rtol=1e-10)


class TestContractsWithoutAnImpliedVolatility:
    expired_or_missing = [("t", 0.0), ("t", -0.1), ("price", np.nan), ("t", np.nan), ("S", np.nan), ("K", np.nan)]
    without_positive_prices = [("S", 0.0), ("S", -5.0), ("K", 0.0), ("K", -5.0)]

    @staticmethod
    def implied_volatility_with_first_row(field, value, on_error):
        arguments = dict(price=[5.0, 5.0], S=[100.0, 100.0], K=[100.0, 100.0], t=[0.5, 0.5], r=0.01, flag="c")
        arguments[field] = [value, arguments[field][1]]
        return vectorized_implied_volatility(**arguments, on_error=on_error, return_as="numpy")

    @pytest.mark.parametrize("field, value", expired_or_missing + without_positive_prices)
    def test_row_is_nan_and_the_other_rows_are_unaffected(self, field, value, upstream):
        values = self.implied_volatility_with_first_row(field, value, "ignore")
        assert np.isnan(values[0])
        expected = upstream.implied_volatility_functions["black_scholes"](5.0, 100.0, 100.0, 0.5, 0.01, "c")
        assert_allclose(values[1], expected, rtol=1e-10)

    @pytest.mark.parametrize("field, value", expired_or_missing)
    @pytest.mark.parametrize("on_error", ["warn", "raise"])
    def test_expired_or_missing_rows_are_nan_without_warning_or_error(self, field, value, on_error):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            values = self.implied_volatility_with_first_row(field, value, on_error)
        assert np.isnan(values[0]) and not np.isnan(values[1])

    def test_black_model_row_at_expiry_is_nan(self, upstream):
        values = vectorized_implied_volatility_black(
            [5.0, 5.0], 100.0, 100.0, 0.01, [0.0, 0.5], "p", on_error="ignore", return_as="numpy")
        assert np.isnan(values[0])
        expected = upstream.implied_volatility_functions["black"](5.0, 100.0, 100.0, 0.01, 0.5, "p")
        assert_allclose(values[1], expected, rtol=1e-10)

    def test_price_equal_to_the_intrinsic_value_has_zero_volatility(self):
        values = vectorized_implied_volatility_black(
            [10.0, 0.0], 100.0, [90.0, 110.0], 0.0, 0.5, "c", on_error="raise", return_as="numpy")
        assert_allclose(values, [0.0, 0.0], atol=0.0)


class TestContractsWithoutTimeValue:
    """
    With an underlying price or a strike that is not positive, the intrinsic value of a contract is also its
    maximum price: a call on an underlying at 0 is worth 0, a put struck at 0 is worth 0, and a call struck at 0
    is worth the underlying price. Such a price is the value of the contract, not a price above its maximum.
    The contract has no implied volatility, so it is NaN like the contracts above, without a warning or an error.
    """

    whole_values = [("c", 0.0, 100.0, 0.0), ("p", 100.0, 0.0, 0.0), ("c", -5.0, 100.0, 0.0),
                    ("p", 100.0, -5.0, 0.0), ("c", 100.0, 0.0, 100.0)]

    @staticmethod
    def implied_volatility_with_first_row(flag, S, K, price, on_error):
        return vectorized_implied_volatility(
            [price, 5.0], [S, 100.0], [K, 100.0], 0.5, 0.01, [flag, "c"], on_error=on_error, return_as="numpy")

    @pytest.mark.parametrize("flag, S, K, price", whole_values)
    @pytest.mark.parametrize("on_error", ["warn", "raise"])
    def test_the_value_of_the_contract_is_nan_without_warning_or_error(self, flag, S, K, price, on_error, upstream):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            values = self.implied_volatility_with_first_row(flag, S, K, price, on_error)
        assert np.isnan(values[0])
        expected = upstream.implied_volatility_functions["black_scholes"](5.0, 100.0, 100.0, 0.5, 0.01, "c")
        assert_allclose(values[1], expected, rtol=1e-10)

    def test_a_price_above_the_value_is_still_above_the_maximum(self):
        with pytest.raises(PriceIsAboveMaximum):
            self.implied_volatility_with_first_row("c", 0.0, 100.0, 5.0, "raise")

    def test_a_price_below_the_value_is_still_below_the_intrinsic_value(self):
        with pytest.raises(PriceIsBelowIntrinsic):
            self.implied_volatility_with_first_row("c", 100.0, 0.0, 5.0, "raise")

    @pytest.mark.parametrize("flag, S, K", [("c", 100.0, 1e-15), ("p", 1e-20, 100.0), ("c", 100.0, 100.0)])
    def test_a_price_at_the_maximum_with_positive_inputs_is_still_above_it(self, flag, S, K):
        """
        With an underlying price and a strike above 0 the contract has time value, and a price at its maximum has
        no implied volatility. That holds when the maximum and the intrinsic value round to the same number, as
        they do for a strike of 1e-15 next to an underlying price of 100, or the other way around.
        """
        price = S if flag == "c" else K
        arguments = dict(price=[price, 5.0], S=[S, 100.0], K=[K, 100.0], t=1.0, r=0.0, flag=[flag, "c"],
                         return_as="numpy")
        with pytest.warns(UserWarning, match=r"Above Maximum Price contracts at index \[0\]"):
            values = vectorized_implied_volatility(**arguments, on_error="warn")
        assert np.isnan(values[0])
        with pytest.raises(PriceIsAboveMaximum):
            vectorized_implied_volatility(**arguments, on_error="raise")


class TestModelArguments:
    def test_dividend_yield_broadcasts_against_scalar_inputs(self, upstream):
        yields = [0.0, 0.02, 0.05]
        values = vectorized_implied_volatility(
            5.0, 100.0, 100.0, 0.5, 0.01, "c", q=yields, model="black_scholes_merton", return_as="numpy")
        function = upstream.implied_volatility_functions["black_scholes_merton"]
        assert_allclose(values, [function(5.0, 100.0, 100.0, 0.5, 0.01, q, "c") for q in yields], rtol=1e-10)

    def test_dividend_yield_and_flag_by_keyword_work_like_scalar_vollib(self, upstream):
        arguments = dict(price=5.0, S=100.0, K=100.0, t=0.5, r=0.01, q=0.02, flag="p")
        values = vectorized_implied_volatility(**arguments, model="black_scholes_merton", return_as="numpy")
        assert_allclose(values, [upstream.implied_volatility_functions["black_scholes_merton"](**arguments)], rtol=1e-10)

    @pytest.mark.parametrize("dividend_yield", [0.02, 1.0])
    def test_dividend_yield_before_flag_as_in_scalar_vollib_raises_value_error(self, dividend_yield):
        with pytest.raises(ValueError):
            vectorized_implied_volatility(
                5.0, 100.0, 100.0, 0.5, 0.01, dividend_yield, "c", model="black_scholes_merton")

    def test_black_scholes_merton_requires_a_dividend_yield(self):
        with pytest.raises(ValueError, match="`q`"):
            vectorized_implied_volatility(5.0, 100.0, 100.0, 0.5, 0.01, "c", model="black_scholes_merton")

    def test_unknown_model_raises_value_error(self):
        with pytest.raises(ValueError, match="Model must be one of"):
            vectorized_implied_volatility(5.0, 100.0, 100.0, 0.5, 0.01, "c", model="bachelier")
