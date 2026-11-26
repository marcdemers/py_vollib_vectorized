import datetime

import pytest
from numpy.testing import assert_allclose

pl = pytest.importorskip("polars")

from polars.testing import assert_frame_equal, assert_series_equal

import py_vollib_vectorized.polars as pvp

from tests.polars_calls import Engines, PolarsCalls
from tests.reference import ContractGrid, UpstreamReference


class Chain:
    """Random contracts as a Polars frame, with the price of each in the pricing model as the `price` column."""

    @staticmethod
    def priced(model, count=6, seed=5):
        frame = PolarsCalls.frame(ContractGrid.random(count=count, seed=seed))
        return frame.with_columns(PolarsCalls.price(model).alias("price"))

    @staticmethod
    def with_value(frame, name, row, value):
        """`frame` with `value` in the column `name` of one row."""
        replacement = pl.lit(value, dtype=frame.schema[name])
        kept = pl.int_range(pl.len()) != row
        return frame.with_columns(pl.when(kept).then(pl.col(name)).otherwise(replacement).alias(name))

    @staticmethod
    def with_scattered_nulls(frame, names):
        """`frame` with nulls in different rows of each of the columns `names`."""
        row = pl.int_range(pl.len())
        return frame.with_columns(
            pl.when(row % (7 + 2 * position) != position).then(pl.col(name)).alias(name)
            for position, name in enumerate(names)
        )


@pytest.fixture(scope="module")
def frame():
    return Chain.priced("black_scholes")


@pytest.fixture(scope="module")
def call_and_put_prices(upstream):
    black_scholes = upstream.price_functions["black_scholes"]
    return [black_scholes(flag, 100.0, 95.0, 0.5, 0.01, 0.2) for flag in ("c", "p")]


@pytest.fixture(scope="module")
def grouped():
    return Chain.priced("black_scholes", count=40).with_columns(group=pl.int_range(pl.len()) % TestContexts.groups)


@pytest.fixture(scope="module")
def grouped_prices(grouped):
    return grouped.with_columns(pvp.black_scholes(*PolarsCalls.columns).alias("expected"))


@pytest.mark.parametrize("model", UpstreamReference.model_names)
@pytest.mark.parametrize("function", PolarsCalls.function_names)
class TestEveryWayToRunAnExpression:
    """
    An expression gives the same column on a DataFrame, on a LazyFrame collected by either engine, and
    when it splits the rows over the thread pool itself. The frames are longer than a few of the blocks
    that `parallel=True` hands to the threads, and their length is not a multiple of the block length.
    """

    rows = 5_003
    ways = [(engine, parallel) for engine in Engines.names for parallel in (False, True)][1:]

    @pytest.mark.parametrize("engine, parallel", ways)
    def test_engines_and_parallel(self, model, function, engine, parallel):
        frame = Chain.priced(model, self.rows)
        expected = frame.select(PolarsCalls.expression(model, function))
        actual = Engines.select(frame, PolarsCalls.expression(model, function, parallel=parallel), engine)
        assert actual.height == self.rows
        assert_frame_equal(actual, expected, check_exact=True)

    @pytest.mark.parametrize("engine, parallel", ways)
    def test_engines_and_parallel_with_nulls(self, model, function, engine, parallel):
        names = PolarsCalls.input_names(model, function)
        frame = Chain.with_scattered_nulls(Chain.priced(model, self.rows), names)
        missing = frame.select(pl.any_horizontal(pl.col(name).is_null() for name in names)).to_series()
        expected = frame.select(PolarsCalls.expression(model, function))
        actual = Engines.select(frame, PolarsCalls.expression(model, function, parallel=parallel), engine)
        assert 0 < missing.sum() < self.rows
        assert_series_equal(actual.to_series().is_null(), missing, check_names=False)
        assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("model", UpstreamReference.model_names)
@pytest.mark.parametrize("function", PolarsCalls.function_names)
class TestMissingValues:
    def test_a_null_in_any_input_is_a_null_for_that_row_only(self, model, function):
        frame = Chain.priced(model)
        expression = PolarsCalls.expression(model, function)
        complete = frame.select(expression).to_series()
        for name in PolarsCalls.input_names(model, function):
            result = Chain.with_value(frame, name, 1, None).select(expression).to_series()
            assert result.is_null().to_list() == [False, True, False, False, False, False], name
            assert_series_equal(result.gather([0, 2, 3, 4, 5]), complete.gather([0, 2, 3, 4, 5]), check_exact=True)

    @pytest.mark.parametrize("null", [pl.lit(None), pl.lit(None, dtype=pl.Float64)], ids=["untyped", "typed"])
    def test_a_null_literal_is_a_null_for_every_row(self, model, function, null):
        frame = Chain.priced(model)
        names = PolarsCalls.input_names(model, function)
        for name in names:
            arguments = [null if argument == name else argument for argument in names]
            result = frame.select(PolarsCalls.expression(model, function, arguments))
            assert result.height == frame.height, name
            assert result.to_series().null_count() == frame.height, name

    def test_a_column_of_nulls_is_a_null_for_every_row(self, model, function):
        frame = Chain.priced(model)
        for name in PolarsCalls.input_names(model, function):
            result = frame.with_columns(pl.lit(None).alias(name)).select(PolarsCalls.expression(model, function))
            assert result.to_series().null_count() == frame.height, name

    def test_nan_is_not_a_missing_value(self, model, function):
        frame = Chain.priced(model)
        expression = PolarsCalls.expression(model, function)
        for name in PolarsCalls.input_names(model, function):
            if name == "flag":
                continue
            result = Chain.with_value(frame, name, 1, float("nan")).select(expression)
            assert result.to_series().null_count() == 0, name
            values = result.unnest("greeks") if function == "all_greeks" else result
            assert all(column.is_nan().to_list() == [False, True, False, False, False, False] for column in values), name


def test_the_fields_of_a_null_struct_are_null():
    frame = Chain.with_value(Chain.priced("black_scholes"), "sigma", 1, None)
    greeks = frame.select(pvp.all_greeks(*PolarsCalls.columns)).unnest("greeks")
    assert greeks.columns == list(PolarsCalls.greek_names)
    assert greeks.null_count().row(0) == (1, 1, 1, 1, 1)
    assert greeks.row(1) == (None, None, None, None, None)


class TestArguments:
    def test_numbers_are_broadcast(self, frame):
        constant = frame.with_columns(t=pl.lit(0.5), r=pl.lit(0.02), sigma=pl.lit(0.3))
        expected = constant.select(pvp.black_scholes(*PolarsCalls.columns))
        actual = frame.select(pvp.black_scholes("flag", "S", "K", 0.5, 0.02, 0.3))
        assert_frame_equal(actual, expected, check_exact=True)
        assert actual.to_series().n_unique() == frame.height

    def test_integers_are_broadcast_as_floats(self, frame):
        expected = frame.select(pvp.black_scholes("flag", "S", "K", 1.0, 0.0, 1.0))
        assert_frame_equal(frame.select(pvp.black_scholes("flag", "S", "K", 1, 0, 1)), expected, check_exact=True)

    def test_expressions_are_used_as_they_are(self, frame):
        expected = frame.with_columns(pl.col("S") * 1.1, pl.col("sigma") + 0.05).select(
            pvp.black_scholes(*PolarsCalls.columns)
        )
        actual = frame.select(pvp.black_scholes("flag", pl.col("S") * 1.1, "K", "t", "r", pl.col("sigma") + 0.05))
        assert_frame_equal(actual, expected, check_exact=True)

    def test_a_series_is_a_column_of_values(self, frame):
        volatilities = pl.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        expected = frame.with_columns(sigma=volatilities).select(pvp.black_scholes(*PolarsCalls.columns))
        actual = frame.select(pvp.black_scholes("flag", "S", "K", "t", "r", volatilities))
        assert_frame_equal(actual, expected, check_exact=True)

    @pytest.mark.parametrize("literal, spelling", [(pl.lit("c"), "c"), (pl.lit("put"), "p"), (1, "c"), (-1, "p")])
    def test_one_flag_for_every_contract(self, frame, literal, spelling):
        expected = frame.with_columns(flag=pl.lit(spelling)).select(pvp.black_scholes(*PolarsCalls.columns))
        actual = frame.select(pvp.black_scholes(literal, "S", "K", "t", "r", "sigma"))
        assert_frame_equal(actual, expected, check_exact=True)

    def test_a_string_is_a_column_name_not_a_flag(self, frame):
        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            frame.select(pvp.black_scholes("c", "S", "K", "t", "r", "sigma"))

    def test_only_literals_give_one_value_that_polars_broadcasts(self, frame, upstream):
        expression = pvp.black_scholes(pl.lit("c"), 100.0, 90.0, 0.5, 0.01, 0.2)
        price = upstream.price_functions["black_scholes"]("c", 100.0, 90.0, 0.5, 0.01, 0.2)
        assert_allclose(frame.select(expression).to_series().to_list(), [price], rtol=1e-12)
        assert_allclose(frame.with_columns(expression)["Price"].to_list(), [price] * frame.height, rtol=1e-12)

    def test_implied_volatility_black_takes_the_rate_before_the_time(self):
        frame = Chain.priced("black")
        expected = frame.select(pvp.implied_volatility("price", "S", "K", "t", "r", "flag", model="black"))
        actual = frame.select(pvp.implied_volatility_black("price", "S", "K", "r", "t", "flag"))
        assert_frame_equal(actual, expected, check_exact=True)
        assert_allclose(actual.to_series().to_numpy(), frame["sigma"].to_numpy(), rtol=1e-6)


class TestFlags:
    arguments = ("S", "K", 0.5, 0.01, 0.2)

    @classmethod
    def prices(cls, flags):
        frame = pl.DataFrame({"flag": flags, "S": [100.0] * len(flags), "K": [95.0] * len(flags)})
        return frame.select(pvp.black_scholes("flag", *cls.arguments)).to_series()

    @pytest.mark.parametrize(
        "call, put",
        [("c", "p"), ("C", "P"), ("call", "put"), ("CALL", "PUT"), ("Call", "Put"), (" call ", " put "), ("1", "-1")],
    )
    def test_spellings_of_call_and_put(self, call, put, call_and_put_prices):
        assert_allclose(self.prices([call, put]).to_list(), call_and_put_prices, rtol=1e-12)

    def test_spellings_can_be_mixed(self, call_and_put_prices):
        call, put = call_and_put_prices
        assert_allclose(self.prices(["PUT", "c", "Call", "p"]).to_list(), [put, call, call, put], rtol=1e-12)

    @pytest.mark.parametrize("dtype", [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64])
    def test_numeric_flags(self, dtype, call_and_put_prices):
        assert_allclose(self.prices(pl.Series([1, -1], dtype=dtype)).to_list(), call_and_put_prices, rtol=1e-12)

    @pytest.mark.parametrize("dtype", [pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64])
    def test_unsigned_flags_are_calls(self, dtype, call_and_put_prices):
        call, _ = call_and_put_prices
        assert_allclose(self.prices(pl.Series([1, 1], dtype=dtype)).to_list(), [call, call], rtol=1e-12)

    @pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["put", "x", "call"])], ids=["categorical", "enum"])
    def test_categorical_flags(self, dtype, call_and_put_prices):
        call, put = call_and_put_prices
        flags = pl.Series(["call", "put", "put", "call"], dtype=dtype)
        assert_allclose(self.prices(flags).to_list(), [call, put, put, call], rtol=1e-12)

    @pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["p", "x", "c"])], ids=["categorical", "enum"])
    @pytest.mark.parametrize("parallel", [False, True])
    def test_categorical_flags_in_a_long_column_with_nulls(self, dtype, parallel):
        frame = Chain.with_scattered_nulls(Chain.priced("black_scholes", 5_003), ["flag"])
        expected = frame.select(pvp.black_scholes(*PolarsCalls.columns))
        categorical = frame.with_columns(pl.col("flag").cast(dtype)).slice(3)
        actual = categorical.select(pvp.black_scholes(*PolarsCalls.columns, parallel=parallel))
        assert 0 < expected.to_series().null_count() < frame.height
        assert_frame_equal(actual, expected.slice(3), check_exact=True)

    def test_a_null_flag_is_a_null(self, call_and_put_prices):
        prices = self.prices(["c", None, "p"])
        assert prices.is_null().to_list() == [False, True, False]
        assert_allclose(prices.drop_nulls().to_list(), call_and_put_prices, rtol=1e-12)

    @pytest.mark.parametrize(
        "flags, named",
        [
            (["c", "x"], 'unsupported flag "x"'),
            (["c", ""], 'unsupported flag ""'),
            (["calls", "p"], 'unsupported flag "calls"'),
            ([1, 0], "unsupported flag 0"),
            ([2.5, 1.0], "unsupported flag 2.5"),
            ([float("nan"), 1.0], "unsupported flag NaN"),
            (pl.Series(["c", "x"], dtype=pl.Categorical), 'unsupported flag "x"'),
        ],
    )
    def test_any_other_flag_fails_the_query_and_is_named(self, flags, named):
        with pytest.raises(pl.exceptions.ComputeError, match=named):
            self.prices(flags)

    @pytest.mark.parametrize(
        "flags, dtype", [([True, False], "bool"), ([datetime.date(2026, 1, 1)] * 2, "date"), ([[1], [-1]], "list")]
    )
    def test_flags_of_another_type_fail_the_query(self, flags, dtype):
        with pytest.raises(pl.exceptions.ComputeError, match=f"the flags `flag` must be .* got {dtype}"):
            self.prices(flags)

    def test_a_lazy_query_fails_when_it_is_collected(self):
        frame = pl.LazyFrame({"flag": ["c", "x"], "S": [100.0, 100.0], "K": [95.0, 95.0]})
        query = frame.select(pvp.black_scholes("flag", *self.arguments))
        with pytest.raises(pl.exceptions.ComputeError, match='unsupported flag "x"'):
            query.collect()


class TestInputTypes:
    """Whole numbers in every column: the cast of each type to Float64 keeps the values."""

    data = {
        "flag": ["c", "p", "c"],
        "S": [100, 100, 110],
        "K": [95, 105, 100],
        "t": [1, 2, 1],
        "r": [0, 0, 1],
        "sigma": [1, 1, 2],
        "q": [0, 1, 0],
        "price": [40, 95, 90],
    }
    integer_and_float_types = [
        pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32,
        pl.Decimal(precision=12, scale=2),
    ]

    @classmethod
    def frame(cls, dtype):
        return pl.DataFrame(cls.data).with_columns(pl.all().exclude("flag").cast(dtype))

    @pytest.mark.parametrize("function", PolarsCalls.function_names)
    @pytest.mark.parametrize("dtype", integer_and_float_types, ids=str)
    def test_numeric_inputs_of_any_type_give_the_float64_result(self, function, dtype):
        expression = PolarsCalls.expression("black_scholes_merton", function)
        expected = self.frame(pl.Float64).select(expression)
        values = expected.unnest("greeks") if function == "all_greeks" else expected
        assert all(column.is_finite().all() for column in values)
        assert_frame_equal(self.frame(dtype).select(expression), expected, check_exact=True)

    @pytest.mark.parametrize(
        "values, dtype", [(["100", "100", "110"], "str"), ([True, True, False], "bool"), ([[1.0]] * 3, "list")]
    )
    def test_inputs_that_are_not_numbers_fail_the_query_and_are_named(self, values, dtype):
        frame = self.frame(pl.Float64).with_columns(pl.Series("K", values))
        with pytest.raises(pl.exceptions.ComputeError, match=f"the input `K` must be numeric, got {dtype}"):
            frame.select(pvp.black_scholes(*PolarsCalls.columns))


class TestContexts:
    groups = 3

    def test_filter(self, grouped, grouped_prices):
        kept = grouped.filter(pvp.black_scholes(*PolarsCalls.columns) > 5.0)
        assert 0 < kept.height < grouped.height
        assert_frame_equal(kept, grouped_prices.filter(pl.col("expected") > 5.0).drop("expected"), check_exact=True)

    @pytest.mark.parametrize("parallel", [False, True])
    def test_group_by_gives_the_values_of_each_group(self, grouped, grouped_prices, parallel):
        expression = pvp.black_scholes(*PolarsCalls.columns, parallel=parallel)
        actual = grouped.group_by("group", maintain_order=True).agg(expression)
        expected = grouped_prices.group_by("group", maintain_order=True).agg(pl.col("expected").alias("Price"))
        assert actual.height == self.groups
        assert_frame_equal(actual, expected, check_exact=True)

    @pytest.mark.parametrize("engine", Engines.lazy_names)
    def test_group_by_aggregates_an_expression(self, grouped, engine):
        volatility = pvp.implied_volatility("price", "S", "K", "t", "r", "flag")
        query = grouped.lazy().group_by("group").agg(volatility.mean().alias("mean")).sort("group")
        expected = grouped.with_columns(volatility).group_by("group").agg(pl.col("IV").mean().alias("mean")).sort("group")
        actual = Engines.collect(query, engine)
        assert actual["group"].to_list() == list(range(self.groups))
        assert_allclose(actual["mean"].to_numpy(), expected["mean"].to_numpy(), rtol=1e-12)

    @pytest.mark.parametrize("parallel", [False, True])
    def test_over(self, grouped, grouped_prices, parallel):
        expression = pvp.black_scholes(*PolarsCalls.columns, parallel=parallel)
        actual = grouped.select(expression.over("group"))
        assert_frame_equal(actual, grouped_prices.select(pl.col("expected").alias("Price")), check_exact=True)

    def test_several_expressions_in_one_context(self, grouped, grouped_prices):
        result = grouped.with_columns(
            pvp.black_scholes(*PolarsCalls.columns),
            pvp.implied_volatility("price", "S", "K", "t", "r", "flag"),
            pvp.all_greeks(*PolarsCalls.columns),
        ).unnest("greeks")
        assert result.columns == grouped.columns + ["Price", "IV", *PolarsCalls.greek_names]
        assert_series_equal(result["Price"], grouped_prices["expected"], check_names=False, check_exact=True)
        for expression in (pvp.implied_volatility("price", "S", "K", "t", "r", "flag"), pvp.vega(*PolarsCalls.columns)):
            alone = grouped.select(expression).to_series()
            assert_series_equal(result[alone.name], alone, check_exact=True)


@pytest.mark.parametrize("function", PolarsCalls.function_names)
class TestShapes:
    model = "black_scholes_merton"

    @classmethod
    def expression(cls, function, **options):
        return PolarsCalls.expression(cls.model, function, **options)

    @pytest.mark.parametrize("engine", Engines.names)
    @pytest.mark.parametrize("parallel", [False, True])
    def test_empty_frame(self, function, engine, parallel):
        frame = Chain.priced(self.model)
        expected = frame.select(self.expression(function))
        actual = Engines.select(frame.head(0), self.expression(function, parallel=parallel), engine)
        assert actual.height == 0
        assert actual.schema == expected.schema

    @pytest.mark.parametrize("parallel", [False, True])
    def test_one_row(self, function, parallel):
        frame = Chain.priced(self.model)
        expected = frame.select(self.expression(function))
        for row in range(frame.height):
            actual = frame.slice(row, 1).select(self.expression(function, parallel=parallel))
            assert_frame_equal(actual, expected.slice(row, 1), check_exact=True)

    @pytest.mark.parametrize("parallel", [False, True])
    def test_columns_in_several_chunks(self, function, parallel):
        frame = Chain.priced(self.model, count=30)
        pieces = pl.concat([frame.slice(0, 7), frame.slice(7, 12), frame.slice(19)], rechunk=False)
        names = PolarsCalls.input_names(self.model, function)
        one_chunk = [pieces[name].rechunk() if name in ("K", "flag") else name for name in names]
        assert pieces["S"].n_chunks() == 3
        assert pieces["K"].rechunk().n_chunks() == 1
        expected = frame.select(self.expression(function))
        for arguments in (names, one_chunk):
            actual = pieces.select(PolarsCalls.expression(self.model, function, arguments, parallel=parallel))
            assert_frame_equal(actual, expected, check_exact=True)

    @pytest.mark.parametrize("engine", Engines.names)
    def test_inputs_of_different_lengths_fail_the_query(self, function, engine):
        frame = Chain.priced(self.model)
        names = PolarsCalls.input_names(self.model, function)
        arguments = [pl.col(name).head(2) if name == "K" else name for name in names]
        with pytest.raises((pl.exceptions.ComputeError, pl.exceptions.ShapeError), match="length"):
            Engines.select(frame, PolarsCalls.expression(self.model, function, arguments), engine)


class TestNamesAndTypes:
    names = {
        "price": "Price", "implied_volatility": "IV", "delta": "delta", "gamma": "gamma", "theta": "theta",
        "rho": "rho", "vega": "vega", "all_greeks": "greeks",
    }
    greeks = pl.Struct({name: pl.Float64 for name in PolarsCalls.greek_names})

    @pytest.mark.parametrize("model", UpstreamReference.model_names)
    @pytest.mark.parametrize("function", PolarsCalls.function_names)
    def test_a_lazy_query_announces_the_schema_of_its_result(self, model, function):
        frame = Chain.priced(model)
        query = frame.lazy().select(PolarsCalls.expression(model, function))
        dtype = self.greeks if function == "all_greeks" else pl.Float64
        assert dict(query.collect_schema()) == {self.names[function]: dtype}
        assert dict(query.collect().schema) == {self.names[function]: dtype}
        assert dict(frame.select(PolarsCalls.expression(model, function)).schema) == {self.names[function]: dtype}

    @pytest.mark.parametrize("function", PolarsCalls.function_names)
    def test_the_result_can_be_renamed(self, function):
        frame = Chain.priced("black_scholes")
        renamed = frame.select(PolarsCalls.expression("black_scholes", function).alias("mine"))
        assert renamed.columns == ["mine"]

    def test_float32_inputs_give_float64_results(self):
        frame = Chain.priced("black_scholes").with_columns(pl.col("S", "K", "t", "r", "sigma").cast(pl.Float32))
        query = frame.lazy().select(pvp.black_scholes(*PolarsCalls.columns), pvp.all_greeks(*PolarsCalls.columns))
        assert dict(query.collect_schema()) == {"Price": pl.Float64, "greeks": self.greeks}
        assert query.collect().schema == query.collect_schema()


class TestModelArgument:
    functions = (pvp.implied_volatility, pvp.delta, pvp.gamma, pvp.theta, pvp.rho, pvp.vega, pvp.all_greeks)

    @pytest.mark.parametrize("function", functions, ids=lambda function: function.__name__)
    def test_unknown_model_raises_value_error(self, function):
        with pytest.raises(ValueError, match="Model must be one of"):
            function("a", "b", "c", "d", "e", "f", model="bachelier")

    @pytest.mark.parametrize("function", functions, ids=lambda function: function.__name__)
    def test_black_scholes_merton_requires_a_dividend_yield(self, function):
        with pytest.raises(ValueError, match="Must pass a `q`"):
            function("a", "b", "c", "d", "e", "f", model="black_scholes_merton")

    @pytest.mark.parametrize("function", PolarsCalls.function_names[1:])
    @pytest.mark.parametrize("model", ["black", "black_scholes"])
    def test_the_other_models_ignore_the_dividend_yield(self, function, model):
        frame = Chain.priced(model)
        expected = frame.select(PolarsCalls.expression(model, function))
        with_dividend = PolarsCalls.expression(model, function, [*PolarsCalls.input_names(model, function), "q"])
        assert_frame_equal(frame.select(with_dividend), expected, check_exact=True)

    def test_the_default_model_is_black_scholes(self):
        frame = Chain.priced("black_scholes")
        for function in PolarsCalls.function_names[1:]:
            default = getattr(pvp, function)(*PolarsCalls.input_names("black_scholes", function))
            expected = frame.select(PolarsCalls.expression("black_scholes", function))
            assert_frame_equal(frame.select(default), expected, check_exact=True)

    def test_the_models_give_different_values(self):
        frame = Chain.priced("black_scholes_merton")
        prices = [frame.select(PolarsCalls.price(model)).to_series() for model in UpstreamReference.model_names]
        deltas = [frame.select(PolarsCalls.greek(model, "delta")).to_series() for model in UpstreamReference.model_names]
        for values in (prices, deltas):
            black, black_scholes, black_scholes_merton = values
            assert (black != black_scholes).all()
            assert (black_scholes != black_scholes_merton).all()
