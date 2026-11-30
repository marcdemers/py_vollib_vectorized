import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from py_vollib_vectorized import get_all_greeks, vectorized_black_scholes, vectorized_implied_volatility, \
    vectorized_implied_volatility_black

from tests.pandas_calls import VectorizedCalls
from tests.reference import ContractGrid, UpstreamReference


class LabelledContracts:
    """Eight contracts whose rows carry labels that are not their positions."""

    indexes = {
        "reordered": pd.Index([5, 3, 1, 7, 0, 2, 6, 4]),
        "shifted": pd.RangeIndex(100, 108),
        "duplicated": pd.Index([0, 1, 2, 3, 0, 1, 2, 3]),
        "labels": pd.Index(list("abcdefgh")),
        "multi": pd.MultiIndex.from_product([["call", "put"], [1, 2, 3, 4]]),
        "dates": pd.date_range("2026-01-05", periods=8, freq="B"),
    }

    @classmethod
    def build(cls, name):
        contracts = ContractGrid.random(count=8, seed=11).set_axis(cls.indexes[name])
        return contracts.assign(price=VectorizedCalls.prices("black_scholes", contracts))


@pytest.fixture(params=list(LabelledContracts.indexes))
def labelled(request):
    return LabelledContracts.build(request.param)


@pytest.mark.parametrize("model", UpstreamReference.model_names)
@pytest.mark.parametrize("return_as", ["series", "dataframe"])
class TestPandasResultsKeepTheIndexOfTheInputs:
    """
    A Series or DataFrame result is labelled like the pandas inputs, so that assigning it to the frame the
    inputs come from puts every value on its own row. Results used to have the positions 0, 1, 2... as index.
    """

    @staticmethod
    def check(result, values, contracts):
        assert result.index.equals(contracts.index)
        assert_array_equal(np.ravel(result.to_numpy()), values)

    def test_prices(self, model, return_as, labelled):
        result = VectorizedCalls.prices(model, labelled, return_as=return_as)
        self.check(result, VectorizedCalls.prices(model, labelled), labelled)

    def test_implied_volatilities(self, model, return_as, labelled):
        result = VectorizedCalls.implied_volatilities(model, labelled, labelled["price"], "ignore", return_as=return_as)
        values = VectorizedCalls.implied_volatilities(model, labelled, labelled["price"], "ignore")
        self.check(result, values, labelled)

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_single_greek(self, model, return_as, greek, labelled):
        result = VectorizedCalls.greek(model, greek, labelled, return_as=return_as)
        self.check(result, VectorizedCalls.greek(model, greek, labelled), labelled)


@pytest.mark.parametrize("model", UpstreamReference.model_names)
def test_all_greeks_keep_the_index_of_the_inputs(model, labelled):
    result = VectorizedCalls.all_greeks(model, labelled, return_as="dataframe")
    assert result.index.equals(labelled.index)
    for greek, values in VectorizedCalls.all_greeks(model, labelled).items():
        assert_array_equal(result[greek].to_numpy(), values)


class TestAssignmentToTheSourceFrame:
    def test_rows_selected_out_of_order_receive_their_own_values(self):
        """The assignment of the evaluation on real data: the rows 5, 3 and 1 of a frame, in that order."""
        contracts = ContractGrid.random(count=6, seed=3)
        contracts["price"] = VectorizedCalls.prices("black", contracts)
        selected = contracts.iloc[[5, 3, 1]].copy()
        arguments = [selected[name] for name in ("price", "S", "K", "r", "t", "flag")]
        selected["iv"] = vectorized_implied_volatility_black(*arguments, return_as="series")
        selected["iv_numpy"] = vectorized_implied_volatility_black(*arguments, return_as="numpy")
        assert selected["iv"].notna().all()
        assert_array_equal(selected["iv"].to_numpy(), selected["iv_numpy"].to_numpy())
        np.testing.assert_allclose(selected["iv"], selected["sigma"], rtol=1e-6)

    def test_a_price_frame_feeds_the_implied_volatility(self):
        """The default result of one function, a one-column DataFrame, is an input of the next one."""
        contracts = LabelledContracts.build("reordered")
        columns = [contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        prices = vectorized_black_scholes(*columns)
        volatilities = vectorized_implied_volatility(prices, *columns[1:5], columns[0])
        assert prices.index.equals(contracts.index)
        assert volatilities.index.equals(contracts.index)
        np.testing.assert_allclose(volatilities["IV"], contracts["sigma"], rtol=1e-6)


class TestWhichInputsLabelTheResult:
    def test_inputs_without_an_index_give_positions(self):
        result = vectorized_black_scholes(["c", "p"], [95.0, 95.0], np.array([100.0, 90.0]), 0.2, 0.2, 0.2)
        assert result.index.equals(pd.RangeIndex(2))

    def test_a_broadcast_series_of_one_value_labels_no_contract(self):
        rate = pd.Series([0.2], index=["rate"])
        strikes = pd.Series([100.0, 90.0], index=["high", "low"])
        result = vectorized_black_scholes(["c", "p"], 95.0, strikes, 0.2, rate, 0.2, return_as="series")
        assert list(result.index) == ["high", "low"]
        positions = vectorized_black_scholes(["c", "p"], 95.0, [100.0, 90.0], 0.2, rate, 0.2, return_as="series")
        assert positions.index.equals(pd.RangeIndex(2))

    def test_one_contract_keeps_its_label(self):
        strike = pd.Series([100.0], index=["only"])
        result = vectorized_black_scholes("c", 95.0, strike, 0.2, 0.2, 0.2, return_as="series")
        assert list(result.index) == ["only"]

    def test_equal_indexes_that_are_separate_objects(self):
        contracts = LabelledContracts.build("labels")
        strikes = pd.Series(contracts["K"].to_numpy(), index=list("abcdefgh"))
        result = vectorized_black_scholes(
            contracts["flag"], contracts["S"], strikes, contracts["t"], contracts["r"], contracts["sigma"])
        assert result.index.equals(contracts.index)

    @pytest.mark.parametrize("return_as", ["series", "dataframe"])
    def test_different_indexes_raise(self, return_as):
        contracts = LabelledContracts.build("reordered")
        columns = [contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        columns[2] = contracts["K"].sort_index()
        with pytest.raises(ValueError, match="different indexes"):
            vectorized_black_scholes(*columns, return_as=return_as)
        with pytest.raises(ValueError, match="different indexes"):
            get_all_greeks(*columns)
        columns[2] = contracts["K"].reset_index(drop=True)
        with pytest.raises(ValueError, match="different indexes"):
            vectorized_implied_volatility(contracts["price"], *columns[1:5], columns[0], return_as=return_as)

    def test_different_indexes_are_combined_by_position_for_numpy_results(self):
        contracts = LabelledContracts.build("reordered")
        columns = [contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        expected = vectorized_black_scholes(*columns, return_as="numpy")
        columns[2] = contracts["K"].reset_index(drop=True)
        assert_array_equal(vectorized_black_scholes(*columns, return_as="numpy"), expected)
        greeks = get_all_greeks(*columns, return_as="dict")
        assert_array_equal(greeks["delta"], VectorizedCalls.greek("black_scholes", "delta", contracts))

    def test_json_result_has_no_labels(self):
        contracts = LabelledContracts.build("labels")
        columns = [contracts[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        greeks = json.loads(get_all_greeks(*columns, return_as="json"))
        assert greeks["delta"] == VectorizedCalls.greek("black_scholes", "delta", contracts).tolist()
