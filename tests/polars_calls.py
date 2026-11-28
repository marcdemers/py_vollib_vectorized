import polars as pl

import py_vollib_vectorized.polars as pvp

from tests.reference import ContractGrid


class Engines:
    """Runs one expression on a DataFrame, eagerly or as a lazy query on one of the engines of Polars."""

    names = ("eager", "in-memory", "streaming")
    lazy_names = ("in-memory", "streaming")
    are_chosen_by_name = tuple(int(part) for part in pl.__version__.split(".")[:2]) >= (1, 25)

    @classmethod
    def collect(cls, lazy_frame, engine):
        if cls.are_chosen_by_name:
            return lazy_frame.collect(engine=engine)
        return lazy_frame.collect(streaming=engine == "streaming")

    @classmethod
    def select(cls, frame, expressions, engine="eager"):
        if engine == "eager":
            return frame.select(expressions)
        return cls.collect(frame.lazy().select(expressions), engine)


class PolarsCalls:
    """Builds the Polars expressions with the contract columns each pricing model needs."""

    columns = ("flag", "S", "K", "t", "r", "sigma")
    greek_names = ("delta", "gamma", "theta", "rho", "vega")
    function_names = ("price", "implied_volatility", *greek_names, "all_greeks")
    price_functions = {
        "black": pvp.black,
        "black_scholes": pvp.black_scholes,
        "black_scholes_merton": pvp.black_scholes_merton,
    }

    @staticmethod
    def frame(contracts, **columns):
        """The pandas frame `contracts` as a Polars frame, with the further `columns`."""
        data = {name: contracts[name].tolist() for name in contracts.columns}
        return pl.DataFrame({**data, **columns})

    @classmethod
    def input_names(cls, model, function):
        """The columns the expression `function` of `model` reads."""
        names = ["price", "S", "K", "t", "r", "flag"] if function == "implied_volatility" else list(cls.columns)
        if model == "black_scholes_merton":
            names.append("q")
        return names

    @classmethod
    def expression(cls, model, function, arguments=None, **options):
        """
        The expression named `function`, one of `function_names`, of the columns that `input_names` lists
        or of the `arguments` that replace them.
        """
        arguments = cls.input_names(model, function) if arguments is None else arguments
        if function == "price":
            return cls.price_functions[model](*arguments, **options)
        return getattr(pvp, function)(*arguments, model=model, **options)

    @classmethod
    def price(cls, model, **options):
        return cls.expression(model, "price", **options)

    @classmethod
    def implied_volatility(cls, model, **options):
        """The implied volatility of the `price` column, from the function made for the Black model when it is the model."""
        if model == "black":
            return pvp.implied_volatility_black("price", "S", "K", "r", "t", "flag", **options)
        return cls.expression(model, "implied_volatility", **options)

    @classmethod
    def greek(cls, model, name, **options):
        return cls.expression(model, name, **options)

    @classmethod
    def all_greeks(cls, model, **options):
        return cls.expression(model, "all_greeks", **options)

    @staticmethod
    def values(frame, expression, engine="eager"):
        return Engines.select(frame, expression, engine).to_series().to_numpy()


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
