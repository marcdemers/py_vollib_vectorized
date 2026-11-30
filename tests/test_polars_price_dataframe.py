import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

pl = pytest.importorskip("polars")

from polars.testing import assert_frame_equal

import py_vollib_vectorized
import py_vollib_vectorized.polars as pvp

from tests.pandas_calls import VectorizedCalls
from tests.polars_calls import Engines, PolarsCalls
from tests.reference import ContractGrid, UpstreamReference


class OptionFrame:
    """The keyword arguments that describe the columns of a frame of contracts to both `price_dataframe` functions."""

    greek_columns = ["delta", "gamma", "theta", "rho", "vega"]
    column_arguments = dict(
        flag_col="flag", underlying_price_col="S", strike_col="K", annualized_tte_col="t", riskfree_rate_col="r",
        dividend_col="q",
    )

    @classmethod
    def price(cls, frame, model="black_scholes", **arguments):
        return pvp.price_dataframe(frame, **{**cls.column_arguments, **arguments}, model=model)

    @classmethod
    def price_with_pandas(cls, contracts, model="black_scholes", **value_columns):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return py_vollib_vectorized.price_dataframe(contracts, **cls.column_arguments, **value_columns, model=model)

    @staticmethod
    def assert_same_values(actual, expected, columns):
        assert list(expected.columns) == columns
        for column in columns:
            assert_array_equal(actual[column].to_numpy(), expected[column].to_numpy(), err_msg=column)


@pytest.fixture(scope="module")
def frame():
    return PolarsCalls.frame(ContractGrid.random(count=12, seed=3))


@pytest.fixture(scope="module")
def priced(frame):
    return OptionFrame.price(frame, sigma_col="sigma")


@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestSameNumbersAsThePandasFunction:
    def test_sigma_column_adds_prices_and_greeks(self, model):
        contracts = ContractGrid.branches()
        added = ["Price", *OptionFrame.greek_columns]
        result = OptionFrame.price(PolarsCalls.frame(contracts), model, sigma_col="sigma")
        assert result.columns == [*contracts.columns, *added]
        OptionFrame.assert_same_values(result, OptionFrame.price_with_pandas(contracts, model, sigma_col="sigma"), added)

    def test_price_column_adds_implied_volatilities_and_greeks(self, model):
        contracts = ContractGrid.branches(r=0.0, q=0.0)
        contracts["price"] = VectorizedCalls.prices(model, contracts)
        added = ["IV", *OptionFrame.greek_columns]
        result = OptionFrame.price(PolarsCalls.frame(contracts), model, price_col="price")
        expected = OptionFrame.price_with_pandas(contracts, model, price_col="price")
        assert result.columns == [*contracts.columns, *added]
        found = result["IV"].is_not_null().to_numpy()
        assert 0.5 < found.mean() < 1.0
        assert_array_equal(found, expected["IV"].notna())
        assert all(result[column].null_count() == (~found).sum() for column in added)
        OptionFrame.assert_same_values(result.filter(pl.Series(found)), expected[found], added)

    def test_price_column_with_discounting(self, model, contracts, upstream):
        priced_contracts = contracts.assign(price=upstream.prices(model, contracts))
        result = OptionFrame.price(PolarsCalls.frame(priced_contracts), model, price_col="price")
        expected = OptionFrame.price_with_pandas(priced_contracts, model, price_col="price")
        assert_allclose(result["IV"].to_numpy(), contracts["sigma"], rtol=1e-6, atol=1e-8)
        assert_allclose(result["IV"].to_numpy(), expected["IV"], rtol=1e-8, atol=1e-10)
        for greek in OptionFrame.greek_columns:
            assert_allclose(result[greek].to_numpy(), expected[greek], rtol=1e-6, atol=1e-8)

    def test_price_and_sigma_columns_add_only_greeks(self, model):
        contracts = ContractGrid.branches().assign(price=1.0)
        with pytest.warns(UserWarning, match="Both `price_col` and `sigma_col`"):
            result = OptionFrame.price(PolarsCalls.frame(contracts), model, price_col="price", sigma_col="sigma")
        assert result.columns == [*contracts.columns, *OptionFrame.greek_columns]
        expected = OptionFrame.price_with_pandas(contracts, model, price_col="price", sigma_col="sigma")
        OptionFrame.assert_same_values(result, expected, OptionFrame.greek_columns)


class TestFrames:
    def test_a_dataframe_stays_a_dataframe_and_keeps_its_columns(self, frame, priced):
        assert isinstance(priced, pl.DataFrame)
        assert_frame_equal(priced.select(frame.columns), frame, check_exact=True)

    @pytest.mark.parametrize("engine", Engines.lazy_names)
    @pytest.mark.parametrize("parallel", [False, True])
    def test_a_lazyframe_stays_lazy(self, frame, priced, engine, parallel):
        query = OptionFrame.price(frame.lazy(), sigma_col="sigma", parallel=parallel)
        assert isinstance(query, pl.LazyFrame)
        assert query.collect_schema().names() == priced.columns
        result = Engines.collect(query, engine)
        assert result.schema == query.collect_schema()
        assert_frame_equal(result, priced, check_exact=True)

    def test_parallel(self, frame, priced):
        assert_frame_equal(OptionFrame.price(frame, sigma_col="sigma", parallel=True), priced, check_exact=True)

    def test_implied_volatilities_feed_the_greeks(self, frame, priced):
        result = OptionFrame.price(frame.with_columns(price=priced["Price"]).drop("sigma"), price_col="price")
        assert_allclose(result["IV"].to_numpy(), frame["sigma"].to_numpy(), rtol=1e-6)
        greeks = result.with_columns(sigma=pl.col("IV")).select(pvp.all_greeks(*PolarsCalls.columns)).unnest("greeks")
        assert_frame_equal(result.select(OptionFrame.greek_columns), greeks, check_exact=True)

    def test_empty_frame(self, frame, priced):
        result = OptionFrame.price(frame.head(0), sigma_col="sigma")
        assert result.height == 0
        assert result.schema == priced.schema

    def test_a_null_gives_nulls_for_that_row(self, frame, priced):
        holed = frame.with_columns(pl.when(pl.int_range(pl.len()) != 2).then(pl.col("K")).alias("K"))
        result = OptionFrame.price(holed, sigma_col="sigma")
        added = ["Price", *OptionFrame.greek_columns]
        assert result.select(added).null_count().row(0) == (1,) * len(added)
        assert result.select(added).row(2) == (None,) * len(added)
        others = priced.select(added).filter(pl.int_range(pl.len()) != 2)
        assert_frame_equal(result.select(added).drop_nulls(), others, check_exact=True)

    def test_numbers_and_expressions_describe_columns_too(self, frame):
        days = frame.with_columns(days=pl.col("t") * 365.0)
        arguments = dict(annualized_tte_col=pl.col("days") / 365.0, riskfree_rate_col=0.03, sigma_col="sigma")
        columns = days.with_columns(t=pl.col("days") / 365.0, r=pl.lit(0.03))
        added = ["Price", *OptionFrame.greek_columns]
        result = OptionFrame.price(days, **arguments)
        assert result.columns == [*days.columns, *added]
        assert_frame_equal(result.select(days.columns), days, check_exact=True)
        expected = OptionFrame.price(columns, sigma_col="sigma")
        assert_frame_equal(result.select(added), expected.select(added), check_exact=True)


class TestColumnsThatAlreadyExist:
    """An added column replaces a column of the same name, after every value is computed from the input columns."""

    def test_stale_results_are_replaced_where_they_are(self, frame, priced):
        stale = frame.select(pl.lit(-1.0).alias("delta"), pl.all(), pl.lit(-1.0).alias("Price"))
        result = OptionFrame.price(stale, sigma_col="sigma")
        assert result.columns == [*stale.columns, "gamma", "theta", "rho", "vega"]
        assert_frame_equal(result.select(priced.columns), priced, check_exact=True)

    def test_an_input_column_named_like_a_result(self, frame, priced):
        renamed = frame.rename({"S": "Price", "K": "delta", "t": "vega"})
        result = pvp.price_dataframe(
            renamed, flag_col="flag", underlying_price_col="Price", strike_col="delta", annualized_tte_col="vega",
            riskfree_rate_col="r", sigma_col="sigma",
        )
        assert result.columns == [*renamed.columns, "gamma", "theta", "rho"]
        added = ["Price", *OptionFrame.greek_columns]
        assert_frame_equal(result.select(added), priced.select(added), check_exact=True)

    def test_a_volatility_column_named_like_the_computed_one(self, frame, priced):
        renamed = frame.rename({"sigma": "IV"})
        result = OptionFrame.price(renamed, sigma_col="IV")
        assert result.columns == [*renamed.columns, "Price", *OptionFrame.greek_columns]
        assert_frame_equal(result.rename({"IV": "sigma"}), priced, check_exact=True)

    def test_a_price_column_named_like_the_computed_volatility(self, frame, priced):
        renamed = frame.with_columns(IV=priced["Price"])
        expected = OptionFrame.price(frame.with_columns(price=priced["Price"]), price_col="price")
        result = OptionFrame.price(renamed, price_col="IV")
        assert result.columns == [*renamed.columns, *OptionFrame.greek_columns]
        assert_frame_equal(result, expected.drop("price"), check_exact=True)


class TestArguments:
    @pytest.mark.parametrize("name", list(OptionFrame.column_arguments)[:5])
    def test_the_five_contract_columns_are_required(self, frame, name):
        with pytest.raises(ValueError, match=f"You must specify a `{name}` argument!"):
            OptionFrame.price(frame, sigma_col="sigma", **{name: None})

    def test_sigma_or_price_column_is_required(self, frame):
        with pytest.raises(ValueError, match="`sigma_col`, `price_col`, or both"):
            OptionFrame.price(frame)

    def test_black_scholes_merton_requires_a_dividend_column(self, frame):
        with pytest.raises(ValueError, match="dividend_col"):
            OptionFrame.price(frame, "black_scholes_merton", sigma_col="sigma", dividend_col=None)

    def test_unknown_model_raises_value_error(self, frame):
        with pytest.raises(ValueError, match="Model must be one of"):
            OptionFrame.price(frame, "bachelier", sigma_col="sigma")

    def test_unknown_column_fails_the_query(self, frame):
        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            OptionFrame.price(frame, sigma_col="volatility")

    @pytest.mark.parametrize(
        "other", [pd.DataFrame({"flag": ["c"]}), {"flag": ["c"]}, np.zeros(3)], ids=["pandas", "dict", "numpy"]
    )
    def test_only_polars_frames_are_priced(self, other):
        with pytest.raises(TypeError, match="`df` must be a polars DataFrame or LazyFrame"):
            OptionFrame.price(other, sigma_col="sigma")
