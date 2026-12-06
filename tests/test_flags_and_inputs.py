import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from py_vollib_vectorized import (
    get_all_greeks,
    vectorized_black_scholes,
    vectorized_delta,
    vectorized_implied_volatility,
)


@pytest.fixture(scope="module")
def call_and_put_prices(upstream):
    black_scholes = upstream.price_functions["black_scholes"]
    return [black_scholes(flag, 100.0, 95.0, 0.5, 0.01, 0.2) for flag in ("c", "p")]


class TestFlags:
    @pytest.mark.parametrize(
        "call, put",
        [("c", "p"), ("C", "P"), ("call", "put"), ("CALL", "PUT"), ("Call", "Put"), (" call ", " put "),
         (1, -1), (1.0, -1.0), ("1", "-1")],
    )
    def test_spellings_of_call_and_put(self, call, put, call_and_put_prices):
        prices = vectorized_black_scholes([call, put], 100.0, 95.0, 0.5, 0.01, 0.2, return_as="numpy")
        assert_allclose(prices, call_and_put_prices, rtol=1e-12)

    def test_spellings_can_be_mixed(self, call_and_put_prices):
        prices = vectorized_black_scholes(["PUT", "c", "Call", "p"], 100.0, 95.0, 0.5, 0.01, 0.2, return_as="numpy")
        call, put = call_and_put_prices
        assert_allclose(prices, [put, call, call, put], rtol=1e-12)

    @pytest.mark.parametrize(
        "container", [list, tuple, np.array, pd.Series, lambda flags: np.array(flags, dtype=object), pd.Categorical]
    )
    def test_flag_containers(self, container, call_and_put_prices):
        prices = vectorized_black_scholes(container(["call", "p"]), 100.0, 95.0, 0.5, 0.01, 0.2, return_as="numpy")
        assert_allclose(prices, call_and_put_prices, rtol=1e-12)

    def test_one_flag_applies_to_every_contract(self, upstream):
        prices = vectorized_black_scholes("put", 100.0, [95.0, 105.0], 0.5, 0.01, 0.2, return_as="numpy")
        black_scholes = upstream.price_functions["black_scholes"]
        assert_allclose(prices, [black_scholes("p", 100.0, strike, 0.5, 0.01, 0.2) for strike in (95.0, 105.0)], rtol=1e-12)

    @pytest.mark.parametrize("flags", [["x", "c"], ["c", ""], ["c", None], [1, 0], [2.0, 1.0], [np.nan, 1.0]])
    def test_unknown_or_missing_flags_raise_value_error(self, flags):
        with pytest.raises(ValueError, match="[Ff]lag"):
            vectorized_black_scholes(flags, 100.0, 95.0, 0.5, 0.01, 0.2)


class ArrayOfAnotherLibrary:
    """Values that numpy turns into an array through `__array__`, as it does a Polars Series or a pyarrow array."""

    def __init__(self, values):
        self.values = values

    def __array__(self, dtype=None, copy=None):
        return np.array(self.values, dtype=dtype)


class TestInputContainers:
    strikes = [90.0, 100.0, 115.0]

    @pytest.mark.parametrize(
        "container",
        [list, tuple, np.array, pd.Series, lambda values: pd.DataFrame({"K": values}), ArrayOfAnotherLibrary],
    )
    def test_numeric_containers(self, container, upstream):
        prices = vectorized_black_scholes("c", 100.0, container(self.strikes), 0.5, 0.01, 0.2, return_as="numpy")
        black_scholes = upstream.price_functions["black_scholes"]
        assert_allclose(prices, [black_scholes("c", 100.0, strike, 0.5, 0.01, 0.2) for strike in self.strikes], rtol=1e-12)

    def test_polars_series(self):
        pl = pytest.importorskip("polars")
        strikes = pl.Series([90.0, None, 115.0])
        prices = vectorized_black_scholes("c", 100.0, strikes, 0.5, 0.01, 0.2, return_as="numpy")
        expected = vectorized_black_scholes("c", 100.0, [90.0, np.nan, 115.0], 0.5, 0.01, 0.2, return_as="numpy")
        np.testing.assert_array_equal(prices, expected)
        assert np.isnan(prices[1])
        ivs = vectorized_implied_volatility(pl.Series(prices), 100.0, strikes, 0.5, 0.01, pl.Series(["c"] * 3),
                                            on_error="ignore", return_as="series")
        assert isinstance(ivs, pd.Series)
        assert_allclose(ivs.to_numpy()[[0, 2]], [0.2, 0.2], rtol=1e-9)

    @pytest.mark.parametrize("library", ["another", "polars"])
    def test_an_array_of_one_column_is_one_value_per_contract(self, library):
        if library == "polars":
            strikes = pytest.importorskip("polars").DataFrame({"K": self.strikes})
        else:
            strikes = ArrayOfAnotherLibrary([[strike] for strike in self.strikes])
        prices = vectorized_black_scholes("c", 100.0, strikes, 0.5, 0.01, 0.2, return_as="numpy")
        expected = vectorized_black_scholes("c", 100.0, self.strikes, 0.5, 0.01, 0.2, return_as="numpy")
        np.testing.assert_array_equal(prices, expected)

    @pytest.mark.parametrize("library", ["another", "polars"])
    def test_an_array_of_more_than_one_column_raises(self, library):
        """Its values would be read row by row, as four strikes."""
        columns = {"a": [90.0, 100.0], "b": [110.0, 120.0]}
        if library == "polars":
            strikes = pytest.importorskip("polars").DataFrame(columns)
        else:
            strikes = ArrayOfAnotherLibrary(np.column_stack(list(columns.values())))
        with pytest.raises(ValueError, match=r"more than \(1\) column"):
            vectorized_black_scholes("c", 100.0, strikes, 0.5, 0.01, 0.2)

    @pytest.mark.parametrize("scalar", [100, 100.0, np.int64(100), np.int32(100), np.float32(100.0), np.float64(100.0)])
    def test_python_and_numpy_scalars(self, scalar, upstream):
        prices = vectorized_black_scholes("c", scalar, self.strikes, 0.5, 0.01, 0.2, return_as="numpy")
        black_scholes = upstream.price_functions["black_scholes"]
        assert_allclose(prices, [black_scholes("c", 100.0, strike, 0.5, 0.01, 0.2) for strike in self.strikes], rtol=1e-12)

    def test_inputs_of_different_lengths_cannot_be_broadcast(self):
        with pytest.raises(ValueError):
            vectorized_black_scholes("c", [100.0, 101.0], self.strikes, 0.5, 0.01, 0.2)

    def test_empty_inputs_give_empty_outputs(self):
        empty = np.array([])
        assert vectorized_black_scholes([], empty, empty, empty, empty, empty, return_as="numpy").shape == (0,)
        assert vectorized_implied_volatility(empty, empty, empty, empty, empty, [], return_as="numpy").shape == (0,)
        assert vectorized_delta([], empty, empty, empty, empty, empty, return_as="numpy").shape == (0,)
        assert get_all_greeks([], empty, empty, empty, empty, empty).shape == (0, 5)


class TestReturnTypes:
    arguments = (["c", "p"], 100.0, [95.0, 105.0], 0.5, 0.01, 0.2)

    @pytest.mark.parametrize("function, name", [(vectorized_black_scholes, "Price"), (vectorized_delta, "delta")])
    def test_series_dataframe_and_array(self, function, name):
        array = function(*self.arguments, return_as="numpy")
        series = function(*self.arguments, return_as="series")
        frame = function(*self.arguments)
        assert isinstance(array, np.ndarray) and array.shape == (2,)
        assert isinstance(series, pd.Series) and series.name == name
        assert isinstance(frame, pd.DataFrame) and list(frame.columns) == [name]
        np.testing.assert_array_equal(series.to_numpy(), array)
        np.testing.assert_array_equal(frame[name].to_numpy(), array)

    def test_all_greeks_as_dataframe_and_dictionary(self):
        frame = get_all_greeks(*self.arguments)
        dictionary = get_all_greeks(*self.arguments, return_as="dict")
        assert list(frame.columns) == ["delta", "gamma", "theta", "rho", "vega"]
        assert list(dictionary) == list(frame.columns)
        for name, values in dictionary.items():
            np.testing.assert_array_equal(frame[name].to_numpy(), values)


def test_star_import_exports_the_public_api():
    namespace = {}
    exec("from py_vollib_vectorized import *", namespace)
    assert {
        "price_dataframe", "get_all_greeks", "vectorized_implied_volatility", "vectorized_implied_volatility_black",
        "vectorized_delta", "vectorized_gamma", "vectorized_rho", "vectorized_vega", "vectorized_theta",
        "vectorized_black", "vectorized_black_scholes", "vectorized_black_scholes_merton",
    } <= set(namespace)
