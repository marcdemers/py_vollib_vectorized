"""
The expressions on frames and columns of several chunks. Polars hands an expression the rows of one chunk
at a time or whole columns, and the expression computes them in tasks of 1,024 rows.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

pl = pytest.importorskip("polars")

from polars.testing import assert_frame_equal

import py_vollib_vectorized.polars as pvp

from tests.polars_calls import Chain, Engines, PolarsCalls
from tests.reference import UpstreamReference


class Pieces:
    """
    Frames in chunks that are shorter than one task, as long as one, and as long as several, with lengths
    that are not all multiples of the length of a task.
    """

    lengths = (1_500, 37, 1_024, 2_442)
    rows = sum(lengths)

    @staticmethod
    def chunk_lengths(series):
        return [len(chunk) for chunk in series.get_chunks()]

    @classmethod
    def of(cls, frame):
        """`frame`, which has `rows` rows, in chunks of the lengths `lengths`."""
        offsets = np.cumsum((0, *cls.lengths[:-1])).tolist()
        pieces = pl.concat([frame.slice(offset, length) for offset, length in zip(offsets, cls.lengths)], rechunk=False)
        assert all(cls.chunk_lengths(column) == list(cls.lengths) for column in pieces)
        return pieces

    @classmethod
    def result_lengths(cls, function):
        """
        The chunks of the result of `function` for whole columns in chunks of the lengths `lengths`: theirs
        for a Float64 column, and one chunk for the struct of all the greeks.
        """
        return [cls.rows] if function == "all_greeks" else list(cls.lengths)

    @classmethod
    def contracts(cls, model, function):
        """Priced contracts in one chunk, with nulls in different rows of each input of the expression `function`."""
        return Chain.with_scattered_nulls(Chain.priced(model, cls.rows), PolarsCalls.input_names(model, function))


@pytest.mark.parametrize("model", UpstreamReference.model_names)
@pytest.mark.parametrize("function", PolarsCalls.function_names)
class TestFramesOfSeveralChunks:
    ways = [(engine, parallel) for engine in Engines.names for parallel in (False, True)]

    @pytest.mark.parametrize("engine, parallel", ways)
    def test_the_values_are_those_of_one_chunk(self, model, function, engine, parallel):
        frame = Pieces.contracts(model, function)
        expected = frame.select(PolarsCalls.expression(model, function))
        actual = Engines.select(Pieces.of(frame), PolarsCalls.expression(model, function, parallel=parallel), engine)
        assert 0 < expected.to_series().null_count() < Pieces.rows
        assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("model", UpstreamReference.model_names)
class TestPricesWithoutAnImpliedVolatility:
    """A price that has no implied volatility gives a null in whichever task, chunk and thread it is computed."""

    factors = (1.0, 0.25, 0.999, 1.001, 4.0)

    @pytest.mark.parametrize("engine, parallel", TestFramesOfSeveralChunks.ways)
    def test_the_nulls_are_those_of_one_chunk(self, model, engine, parallel):
        names = PolarsCalls.input_names(model, "implied_volatility")
        factors = pl.Series(np.resize(self.factors, Pieces.rows))
        frame = Pieces.contracts(model, "implied_volatility").with_columns(pl.col("price") * factors)
        expected = frame.select(PolarsCalls.implied_volatility(model))
        without_an_input = frame.select(pl.any_horizontal(pl.col(name).is_null() for name in names)).to_series().sum()
        assert without_an_input < expected.to_series().null_count() < Pieces.rows
        assert expected.to_series().is_nan().sum() == 0
        pieces = Pieces.of(frame)
        actual = Engines.select(pieces, PolarsCalls.implied_volatility(model, parallel=parallel), engine)
        assert_frame_equal(actual, expected, check_exact=True)
        columns = [pieces[name] for name in names]
        in_one_call = pl.select(PolarsCalls.expression(model, "implied_volatility", columns, parallel=parallel))
        assert Pieces.chunk_lengths(in_one_call.to_series()) == list(Pieces.lengths)
        assert_frame_equal(in_one_call, expected, check_exact=True)


@pytest.mark.parametrize("function", PolarsCalls.function_names)
@pytest.mark.parametrize("parallel", [False, True])
class TestWholeColumnsOfSeveralChunks:
    """
    Polars hands an expression whole columns when it cannot evaluate it for one chunk at a time. Here every
    argument is a Series, which is the case. A Float64 result has the chunks of the columns, so that it lines
    up with them, and the chunks that most of them have when they differ. The struct of all the greeks has one
    chunk: Polars 1.2 to 1.9 keep only the first chunk of a struct in several chunks that an expression returns.
    """

    model = "black_scholes_merton"

    @classmethod
    def select(cls, function, columns, parallel):
        return pl.select(PolarsCalls.expression(cls.model, function, columns, parallel=parallel))

    def test_the_result_has_the_chunks_of_columns_that_have_the_same_chunks(self, function, parallel):
        frame = Pieces.contracts(self.model, function)
        pieces = Pieces.of(frame)
        columns = [pieces[name] for name in PolarsCalls.input_names(self.model, function)]
        actual = self.select(function, columns, parallel)
        assert Pieces.chunk_lengths(actual.to_series()) == Pieces.result_lengths(function)
        assert_frame_equal(actual, frame.select(PolarsCalls.expression(self.model, function)), check_exact=True)

    def test_scalars_do_not_change_the_chunks_of_the_result(self, function, parallel):
        frame = Pieces.contracts(self.model, function)
        pieces = Pieces.of(frame)
        names = PolarsCalls.input_names(self.model, function)
        actual = self.select(function, [0.03 if name == "r" else pieces[name] for name in names], parallel)
        expected = frame.with_columns(r=pl.lit(0.03)).select(PolarsCalls.expression(self.model, function))
        assert Pieces.chunk_lengths(actual.to_series()) == Pieces.result_lengths(function)
        assert_frame_equal(actual, expected, check_exact=True)
        missing = self.select(function, [pl.lit(None) if name == "r" else pieces[name] for name in names], parallel)
        assert Pieces.chunk_lengths(missing.to_series()) == Pieces.result_lengths(function)
        assert missing.to_series().null_count() == Pieces.rows

    def test_the_result_has_the_chunks_that_most_of_the_columns_have(self, function, parallel):
        frame = Pieces.contracts(self.model, function)
        pieces = Pieces.of(frame)
        halves = pl.concat([frame.slice(0, 2_000), frame.slice(2_000)], rechunk=False)
        names = PolarsCalls.input_names(self.model, function)
        expected = frame.select(PolarsCalls.expression(self.model, function))
        others = {"K": frame["K"], "flag": halves["flag"]}
        actual = self.select(function, [others.get(name, pieces[name]) for name in names], parallel)
        assert Pieces.chunk_lengths(actual.to_series()) == Pieces.result_lengths(function)
        assert_frame_equal(actual, expected, check_exact=True)
        others = {"K": pieces["K"], "flag": halves["flag"]}
        actual = self.select(function, [others.get(name, frame[name]) for name in names], parallel)
        assert actual.to_series().n_chunks() == 1
        assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("function", PolarsCalls.function_names)
@pytest.mark.parametrize("parallel", [False, True])
class TestGroupsOfSeveralChunks:
    """In a window and in a group-by, Polars hands an expression the whole columns of a frame of several chunks."""

    model = "black_scholes_merton"
    groups = 3

    @classmethod
    def frames(cls, function):
        """Contracts in `groups` groups whose rows alternate, in one chunk and in several."""
        frame = Pieces.contracts(cls.model, function).with_columns(group=pl.int_range(pl.len()) % cls.groups)
        return frame, Pieces.of(frame)

    def test_over(self, function, parallel):
        frame, pieces = self.frames(function)
        expected = frame.select(PolarsCalls.expression(self.model, function))
        actual = pieces.select(PolarsCalls.expression(self.model, function, parallel=parallel).over("group"))
        assert_frame_equal(actual, expected, check_exact=True)

    def test_group_by(self, function, parallel):
        frame, pieces = self.frames(function)
        expression = PolarsCalls.expression(self.model, function)
        results = frame.with_columns(expression).group_by("group", maintain_order=True)
        expected = results.agg(pl.col(expression.meta.output_name()))
        grouped = pieces.group_by("group", maintain_order=True)
        actual = grouped.agg(PolarsCalls.expression(self.model, function, parallel=parallel))
        assert actual.height == self.groups
        assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("parallel", [False, True])
class TestTypesInLongColumns:
    """Columns that are not Float64 are converted for the rows of one task at a time."""

    model = "black_scholes_merton"
    numbers = ("S", "K", "t", "r", "sigma", "q", "price")

    @classmethod
    def results(cls, function, frame, parallel):
        """The results for `frame` in one call, for its chunks one at a time, and for its chunks in one call."""
        pieces = Pieces.of(frame)
        columns = [pieces[name] for name in PolarsCalls.input_names(cls.model, function)]
        return [
            frame.select(PolarsCalls.expression(cls.model, function, parallel=parallel)),
            pieces.select(PolarsCalls.expression(cls.model, function, parallel=parallel)),
            pl.select(PolarsCalls.expression(cls.model, function, columns, parallel=parallel)),
        ]

    @pytest.mark.parametrize("function", PolarsCalls.function_names)
    @pytest.mark.parametrize("dtype", [pl.Float32, pl.Decimal(precision=24, scale=9)], ids=str)
    def test_numbers_of_another_type_give_the_results_of_their_cast_to_float64(self, parallel, function, dtype):
        frame = Pieces.contracts(self.model, function).with_columns(pl.col(self.numbers).cast(dtype))
        expected = frame.with_columns(pl.col(self.numbers).cast(pl.Float64)).select(
            PolarsCalls.expression(self.model, function)
        )
        values = expected.unnest("greeks") if function == "all_greeks" else expected
        assert all(0 < column.is_finite().sum() < Pieces.rows for column in values)
        for actual in self.results(function, frame, parallel):
            assert_frame_equal(actual, expected, check_exact=True)

    @pytest.mark.parametrize(
        "dtype", [pl.Int8, pl.Float64, pl.Categorical, pl.Enum(["p", "x", "c"])], ids=["int8", "float64", "categorical", "enum"]
    )
    def test_flags_of_another_type_give_the_results_of_strings(self, parallel, dtype):
        frame = Pieces.contracts(self.model, "price")
        expected = frame.select(PolarsCalls.price(self.model))
        flags = pl.col("flag") if dtype in (pl.Categorical, pl.Enum) else pl.col("flag").replace_strict({"c": 1, "p": -1})
        for actual in self.results("price", frame.with_columns(flags.cast(dtype)), parallel):
            assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("parallel", [False, True])
class TestSeveralErrors:
    """
    With `parallel=True` the tasks of one call run in any order. The error of the call is the error of its
    first row that has one, whichever task fails first.
    """

    rows = (4_000, 100, 2_500)
    repeats = 5

    @classmethod
    def raises_for_the_first_row(cls, frame, flags, named, parallel):
        for row, flag in zip(cls.rows, flags):
            frame = Chain.with_value(frame, "flag", row, flag)
        for _ in range(cls.repeats):
            with pytest.raises(pl.exceptions.ComputeError, match=named):
                frame.select(pvp.black_scholes(*PolarsCalls.columns, parallel=parallel))

    def test_flags_as_strings(self, parallel):
        frame = Chain.priced("black_scholes", Pieces.rows)
        self.raises_for_the_first_row(frame, ("y", "x", "z"), 'unsupported flag "x"', parallel)

    def test_flags_as_categories(self, parallel):
        frame = Chain.priced("black_scholes", Pieces.rows).with_columns(pl.col("flag").cast(pl.Enum(["c", "p", "x", "y", "z"])))
        self.raises_for_the_first_row(frame, ("y", "x", "z"), 'unsupported flag "x"', parallel)

    def test_flags_as_numbers(self, parallel):
        signs = pl.col("flag").replace_strict({"c": 1.0, "p": -1.0})
        frame = Chain.priced("black_scholes", Pieces.rows).with_columns(signs)
        self.raises_for_the_first_row(frame, (3.0, 2.5, 0.0), "unsupported flag 2.5", parallel)


class TestSeriesArgumentsOnFewThreads:
    """
    A Series among the arguments of an expression on a frame of several chunks. Before Polars 1.17, a pool of
    few threads evaluates the chunks of the frame one at a time, with the whole Series. The size of the pool is
    set when Polars is imported, so each case runs in a new interpreter.
    """

    code = """
import polars as pl
import py_vollib_vectorized.polars as pvp

rows = 30
frame = pl.DataFrame({
    "flag": ["c", "p", "p"] * 10, "S": [90.0 + row for row in range(rows)], "K": [100.0 + row % 7 for row in range(rows)],
    "t": [0.5] * rows, "r": [0.01] * rows, "sigma": [0.2 + row / 100 for row in range(rows)],
})
frame = frame.with_columns(pvp.black_scholes("flag", "S", "K", "t", "r", "sigma").alias("price"))
pieces = pl.concat([frame.slice(0, 7), frame.slice(7, 12), frame.slice(19)], rechunk=False)
strikes = pieces["K"].rechunk()
assert pieces.n_chunks() == 3 and strikes.n_chunks() == 1
for parallel in (False, True):
    expressions = {
        "price": lambda K: pvp.black_scholes("flag", "S", K, "t", "r", "sigma", parallel=parallel),
        "volatility": lambda K: pvp.implied_volatility("price", "S", K, "t", "r", "flag", parallel=parallel),
        "greeks": lambda K: pvp.all_greeks("flag", "S", K, "t", "r", "sigma", parallel=parallel),
    }
    for name, expression in expressions.items():
        expected = frame.select(expression("K"))
        assert pieces.select(expression(strikes)).equals(expected), name
        assert pieces.lazy().select(expression(strikes)).collect().equals(expected), name
print(pl.thread_pool_size())
"""

    @pytest.mark.parametrize("threads", [1, 2, 4])
    def test_the_values_are_those_of_columns_of_the_frame(self, threads):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "POLARS_MAX_THREADS": str(threads)}
        completed = subprocess.run([sys.executable, "-c", self.code], capture_output=True, text=True, env=environment)
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == str(threads)
