"""
Times the Black-Scholes pricing of option contracts followed by the inversion of the prices into implied
volatilities: with the scalar functions of vollib called contract by contract, with the pandas API of this
library and with its Polars expressions.

The script writes docs/_static/benchmark.png and docs/_static/benchmark_table.rst.
On top of the requirements of the library it needs polars, matplotlib, seaborn and tabulate.
"""
import json
import signal
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import seaborn as sns
from vollib.black_scholes import black_scholes
from vollib.black_scholes.implied_volatility import implied_volatility

import py_vollib_vectorized
import py_vollib_vectorized.polars as pvp


class TimeLimit(Exception):
    """Raised in a method that runs for longer than the limit."""


class Contracts:
    """The first 100 contracts of the test data of the library as calls and as puts, repeated and shuffled."""

    source = Path(__file__).resolve().parent.parent / "tests" / "test_data_py_vollib.json"
    columns = ["flag", "S", "K", "t", "R", "v"]

    @classmethod
    def load(cls, count):
        with open(cls.source, "rb") as file:
            data = json.load(file)
        quotes = pd.DataFrame(data["data"], index=data["index"], columns=data["columns"]).iloc[:100]
        chain = pd.concat([quotes.assign(flag="c"), quotes.assign(flag="p")], ignore_index=True)[cls.columns]
        repeated = pd.concat([chain] * -(-count // len(chain)), ignore_index=True)
        return repeated.sample(frac=1.0, random_state=0).iloc[:count].reset_index(drop=True)

    @classmethod
    def to_polars(cls, contracts):
        return pl.DataFrame({name: contracts[name].to_numpy() for name in cls.columns})


class ScalarVollib:
    """
    The scalar functions of vollib, called once per contract in four ways.

    The functions are bound by the imports above, before the import of `py_vollib_vectorized` replaces them
    in the vollib modules, and `check` makes sure of it.
    """

    @staticmethod
    def check():
        for function in (black_scholes, implied_volatility):
            if function.__module__.startswith("py_vollib_vectorized"):
                raise RuntimeError("Import the scalar functions of vollib before `py_vollib_vectorized`.")

    @staticmethod
    def price(row):
        return black_scholes(row["flag"], row["S"], row["K"], row["t"], row["R"], row["v"])

    @staticmethod
    def volatility(row, price):
        return implied_volatility(price, row["S"], row["K"], row["t"], row["R"], row["flag"])

    @classmethod
    def apply(cls, contracts):
        priced = contracts.assign(price=contracts.apply(cls.price, axis=1))
        return priced.apply(lambda row: cls.volatility(row, row["price"]), axis=1)

    @classmethod
    def forloop(cls, contracts):
        prices = []
        for position in range(len(contracts)):
            prices.append(cls.price(contracts.iloc[position]))
        volatilities = []
        for position in range(len(contracts)):
            volatilities.append(cls.volatility(contracts.iloc[position], prices[position]))
        return volatilities

    @classmethod
    def iterrows(cls, contracts):
        prices = []
        for _, row in contracts.iterrows():
            prices.append(cls.price(row))
        volatilities = []
        for (_, row), price in zip(contracts.iterrows(), prices):
            volatilities.append(cls.volatility(row, price))
        return volatilities

    @classmethod
    def listcomp(cls, contracts):
        prices = [cls.price(contracts.iloc[position]) for position in range(len(contracts))]
        return [cls.volatility(contracts.iloc[position], prices[position]) for position in range(len(contracts))]


class ThisLibrary:
    """The pandas API of this library on a pandas DataFrame, and its Polars expressions on a Polars DataFrame."""

    @staticmethod
    def vectorized(contracts):
        S, K, t, r, flag = (contracts[name] for name in ("S", "K", "t", "R", "flag"))
        prices = py_vollib_vectorized.vectorized_black_scholes(flag, S, K, t, r, contracts["v"], return_as="series")
        return py_vollib_vectorized.vectorized_implied_volatility(prices, S, K, t, r, flag, on_error="ignore")

    @staticmethod
    def polars(frame, parallel=False):
        priced = frame.with_columns(pvp.black_scholes("flag", "S", "K", "t", "R", "v", parallel=parallel))
        return priced.with_columns(pvp.implied_volatility("Price", "S", "K", "t", "R", "flag", parallel=parallel))

    @classmethod
    def polars_parallel(cls, frame):
        return cls.polars(frame, parallel=True)


class Benchmark:
    """
    Every method runs `repetitions` times on each number of contracts, for at most `limit_seconds` per run.
    A method that reaches the limit is not run again and counts for the limit from there on.
    The compiled functions run once before the timings, which therefore leave out the compilation of the
    numba kernels and the loading of the Polars plugin.
    """

    limit_seconds = 60
    repetitions = 10
    contract_counts = (10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000)
    static = Path(__file__).resolve().parent.parent / "docs" / "_static"
    pandas_methods = {
        "apply": ScalarVollib.apply,
        "forloop": ScalarVollib.forloop,
        "iterrows": ScalarVollib.iterrows,
        "listcomp": ScalarVollib.listcomp,
        "vectorized (this library)": ThisLibrary.vectorized,
    }
    polars_methods = {
        "polars (this library)": ThisLibrary.polars,
        "polars, parallel=True (this library)": ThisLibrary.polars_parallel,
    }

    @staticmethod
    def stop(signum, frame):
        raise TimeLimit

    @classmethod
    def seconds(cls, method, contracts):
        start = perf_counter()
        signal.alarm(cls.limit_seconds)
        try:
            method(contracts)
        except TimeLimit:
            pass
        finally:
            signal.alarm(0)
        return perf_counter() - start

    @classmethod
    def timings(cls):
        ScalarVollib.check()
        signal.signal(signal.SIGALRM, cls.stop)
        contracts = Contracts.load(max(cls.contract_counts))
        frame = Contracts.to_polars(contracts)
        ThisLibrary.vectorized(contracts.iloc[:10])
        for method in cls.polars_methods.values():
            method(frame.head(10))
        rows = []
        at_the_limit = set()
        for count in cls.contract_counts:
            inputs = {name: (method, contracts.iloc[:count]) for name, method in cls.pandas_methods.items()}
            inputs.update({name: (method, frame.head(count)) for name, method in cls.polars_methods.items()})
            for _ in range(cls.repetitions):
                row = {"N": count}
                for name, (method, data) in inputs.items():
                    row[name] = float(cls.limit_seconds) if name in at_the_limit else cls.seconds(method, data)
                    if row[name] >= cls.limit_seconds:
                        at_the_limit.add(name)
                rows.append(row)
        return pd.DataFrame(rows)

    @classmethod
    def plot(cls, timings):
        melted = timings.melt(id_vars="N", var_name="method")
        figure, axes = plt.subplots(figsize=(9.6, 4.8))
        sns.lineplot(
            data=melted, x="N", y="value", hue="method", style="method", markers=True, dashes=False, ax=axes
        )
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.set_title(
            "Time to price option contracts and to compute their implied volatilities\n"
            f"(mean of {cls.repetitions} runs, each capped at {cls.limit_seconds} s)"
        )
        axes.set_xlabel("Number of contracts")
        axes.set_ylabel("Time (s)")
        axes.grid(True, which="major", alpha=0.3)
        sns.move_legend(axes, "center left", bbox_to_anchor=(1.02, 0.5), title=None, frameon=False)
        figure.savefig(cls.static / "benchmark.png", bbox_inches="tight")

    @classmethod
    def tabulate(cls, timings):
        means = timings.groupby("N").mean().T
        means.columns = [f"{count:,}" for count in means.columns]
        with open(cls.static / "benchmark_table.rst", "w") as file:
            means.to_markdown(file, index=True, tablefmt="grid", floatfmt=".3g")

    @classmethod
    def run(cls):
        timings = cls.timings()
        cls.plot(timings)
        cls.tabulate(timings)


if __name__ == "__main__":
    Benchmark.run()
