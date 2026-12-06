import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from py_vollib_vectorized import price_dataframe

from tests.reference import UpstreamReference


class OptionFrame:
    """A small frame of contracts and the keyword arguments that describe its columns to `price_dataframe`."""

    greek_columns = ["delta", "gamma", "theta", "rho", "vega"]
    column_arguments = dict(
        flag_col="flag", underlying_price_col="S", strike_col="K", annualized_tte_col="t", riskfree_rate_col="r",
        dividend_col="q",
    )

    @staticmethod
    def build(index=None):
        return pd.DataFrame(
            {
                "flag": ["c", "p", "c", "p"],
                "S": [95.0, 95.0, 100.0, 60.0],
                "K": [100.0, 90.0, 100.0, 65.0],
                "t": [0.2, 0.3, 1.0, 0.05],
                "r": [0.02, 0.025, 0.01, 0.03],
                "sigma": [0.2, 0.25, 0.3, 0.4],
                "q": [0.0, 0.01, 0.02, 0.03],
            },
            index=index,
        )

    @classmethod
    def price(cls, df, model="black_scholes", inplace=False, **value_columns):
        return price_dataframe(df, **cls.column_arguments, **value_columns, model=model, inplace=inplace)


@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestComputedColumns:
    def test_sigma_column_gives_prices_and_greeks(self, model, upstream):
        df = OptionFrame.build()
        result = OptionFrame.price(df, model, sigma_col="sigma")
        assert list(result.columns) == ["Price"] + OptionFrame.greek_columns
        assert_allclose(result["Price"], upstream.prices(model, df), rtol=1e-10)
        for greek in OptionFrame.greek_columns:
            assert_allclose(result[greek], upstream.greeks(model, greek, df), rtol=1e-6, atol=1e-8)

    def test_price_column_gives_implied_volatilities_and_greeks(self, model, upstream):
        df = OptionFrame.build()
        df["price"] = upstream.prices(model, df)
        result = OptionFrame.price(df, model, price_col="price")
        assert list(result.columns) == ["IV"] + OptionFrame.greek_columns
        assert_allclose(result["IV"], df["sigma"], rtol=1e-8)
        for greek in OptionFrame.greek_columns:
            assert_allclose(result[greek], upstream.greeks(model, greek, df), rtol=1e-6, atol=1e-8)

    def test_price_and_sigma_columns_give_only_greeks(self, model, upstream):
        df = OptionFrame.build()
        df["price"] = 1.0
        with pytest.warns(UserWarning, match="Both `price_col` and `sigma_col`"):
            result = OptionFrame.price(df, model, price_col="price", sigma_col="sigma")
        assert list(result.columns) == OptionFrame.greek_columns
        for greek in OptionFrame.greek_columns:
            assert_allclose(result[greek], upstream.greeks(model, greek, df), rtol=1e-6, atol=1e-8)


@pytest.fixture(scope="module")
def expected():
    return OptionFrame.price(OptionFrame.build(), sigma_col="sigma")


class TestIndexHandling:
    """Results follow the row order of the input, whatever its index (issue #16 and the earlier, closed issue #4)."""

    indexes = [
        [10, 20, 30, 40],
        [3, 2, 1, 0],
        [0, 0, 1, 1],
        ["a", "b", "c", "d"],
        pd.MultiIndex.from_product([["call", "put"], [1, 2]]),
        pd.date_range("2026-01-01", periods=4),
    ]
    index_names = ["shifted", "reversed", "duplicated", "labels", "multi", "dates"]

    @pytest.mark.parametrize("index", indexes, ids=index_names)
    def test_new_frame_keeps_the_index_and_the_row_order(self, index, expected):
        df = OptionFrame.build(index)
        untouched = df.copy()
        result = OptionFrame.price(df, sigma_col="sigma")
        assert result.index.equals(df.index)
        np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy())
        pd.testing.assert_frame_equal(df, untouched)

    @pytest.mark.parametrize("index", indexes, ids=index_names)
    def test_inplace_appends_the_columns_in_row_order(self, index, expected):
        df = OptionFrame.build(index)
        untouched = df.copy()
        assert OptionFrame.price(df, sigma_col="sigma", inplace=True) is None
        assert list(df.columns) == list(untouched.columns) + list(expected.columns)
        np.testing.assert_array_equal(df[expected.columns].to_numpy(), expected.to_numpy())
        pd.testing.assert_frame_equal(df[untouched.columns], untouched)

    @pytest.mark.parametrize("index", indexes, ids=index_names)
    def test_implied_volatility_keeps_the_row_order(self, index, upstream):
        df = OptionFrame.build(index)
        df["price"] = upstream.prices("black_scholes", OptionFrame.build())
        result = OptionFrame.price(df, price_col="price")
        assert result.index.equals(df.index)
        assert_allclose(result["IV"].to_numpy(), df["sigma"].to_numpy(), rtol=1e-8)


class TestCallsFollowedByPuts:
    """
    The option chain reported in issue #16: nine calls followed by the nine puts of the same strikes,
    concatenated so that every index label appears twice. The puts used to receive the implied
    volatility and the greeks of the call that shares their label.
    """

    strikes = [320.0, 322.5, 325.0, 327.5, 330.0, 332.5, 335.0, 337.5, 340.0]
    call_mids = [11.325, 8.9, 6.875, 5.125, 3.625, 2.415, 1.535, 0.955, 0.575]
    put_mids = [0.585, 0.905, 1.42, 2.17, 3.175, 4.5, 6.15, 8.375, 10.5]
    call_ivs_printed_in_the_issue = [
        0.295633059, 0.255320828, 0.250937862, 0.250810611, 0.248345739, 0.245168038, 0.244567854, 0.247850054,
        0.251753959,
    ]
    call_deltas_printed_in_the_issue = [
        0.869912166, 0.840031264, 0.759211322, 0.654893962, 0.538257409, 0.416486845, 0.302309547, 0.208801732,
        0.137681226,
    ]

    @classmethod
    def chain(cls):
        halves = [
            pd.DataFrame({"putCall": flag, "mid": mids, "strikePrice": cls.strikes})
            for flag, mids in (("c", cls.call_mids), ("p", cls.put_mids))
        ]
        return pd.concat(halves).assign(underlying=330.5, riskfree=0.05628, yearsToExpiration=0.009998644)

    def test_puts_get_their_own_implied_volatility_and_greeks(self, upstream):
        df = self.chain()
        assert list(df.index) == list(range(9)) * 2
        price_dataframe(
            df, flag_col="putCall", underlying_price_col="underlying", strike_col="strikePrice",
            annualized_tte_col="yearsToExpiration", riskfree_rate_col="riskfree", price_col="mid",
            model="black_scholes", inplace=True,
        )
        contracts = pd.DataFrame(
            {
                "flag": df["putCall"].to_numpy(),
                "S": df["underlying"].to_numpy(),
                "K": df["strikePrice"].to_numpy(),
                "t": df["yearsToExpiration"].to_numpy(),
                "r": df["riskfree"].to_numpy(),
            }
        )
        contracts["sigma"] = upstream.implied_volatilities("black_scholes", contracts, df["mid"])
        assert_allclose(df["IV"].to_numpy(), contracts["sigma"], rtol=1e-8)
        for greek in OptionFrame.greek_columns:
            assert_allclose(
                df[greek].to_numpy(), upstream.greeks("black_scholes", greek, contracts), rtol=1e-6, atol=1e-8
            )
        assert_allclose(df["IV"].to_numpy()[:9], self.call_ivs_printed_in_the_issue, rtol=1e-6)
        assert_allclose(df["delta"].to_numpy()[:9], self.call_deltas_printed_in_the_issue, rtol=1e-6)
        assert (df["delta"].to_numpy()[9:] < 0).all()


class TestArguments:
    def test_sigma_or_price_column_is_required(self):
        with pytest.raises(ValueError, match="`sigma_col`, `price_col`, or both"):
            OptionFrame.price(OptionFrame.build())

    def test_black_scholes_merton_requires_a_dividend_column(self):
        arguments = {**OptionFrame.column_arguments, "dividend_col": None}
        with pytest.raises(ValueError, match="dividend_col"):
            price_dataframe(OptionFrame.build(), **arguments, sigma_col="sigma", model="black_scholes_merton")

    def test_unknown_column_raises_value_error(self):
        with pytest.raises(ValueError, match="not found in dataframe"):
            OptionFrame.price(OptionFrame.build(), sigma_col="volatility")

    def test_unknown_model_raises_value_error(self):
        with pytest.raises(ValueError, match="Model must be one of"):
            OptionFrame.price(OptionFrame.build(), model="bachelier", sigma_col="sigma")

    def test_empty_frame(self):
        result = OptionFrame.price(OptionFrame.build().iloc[:0], sigma_col="sigma")
        assert result.shape == (0, 6)


@pytest.mark.parametrize("lazy", [False, True], ids=["DataFrame", "LazyFrame"])
def test_a_polars_frame_is_pointed_to_the_polars_function(lazy):
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame(OptionFrame.build().to_dict(orient="list"))
    with pytest.raises(TypeError, match="py_vollib_vectorized.polars.price_dataframe"):
        price_dataframe(frame.lazy() if lazy else frame, **OptionFrame.column_arguments, sigma_col="sigma")
