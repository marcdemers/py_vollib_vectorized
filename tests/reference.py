import importlib

import numpy as np
import pandas as pd


class UpstreamReference:
    """
    Scalar vollib functions, captured before `py_vollib_vectorized` replaces them.

    Importing `py_vollib_vectorized` monkey-patches vollib, so this module must be imported first.
    `tests/conftest.py` does that for every test run.
    """

    model_names = ("black", "black_scholes", "black_scholes_merton")
    greek_names = ("delta", "gamma", "theta", "rho", "vega")
    price_functions = {}
    implied_volatility_functions = {}
    greek_functions = {}

    @classmethod
    def capture(cls):
        for model in cls.model_names:
            module = importlib.import_module(f"vollib.{model}")
            implied_volatility = importlib.import_module(f"vollib.{model}.implied_volatility")
            numerical = importlib.import_module(f"vollib.{model}.greeks.numerical")
            cls.price_functions[model] = getattr(module, model)
            cls.implied_volatility_functions[model] = implied_volatility.implied_volatility
            cls.greek_functions[model] = {name: getattr(numerical, name) for name in cls.greek_names}
        captured = list(cls.price_functions.values()) + list(cls.implied_volatility_functions.values())
        if any(function.__module__.startswith("py_vollib_vectorized") for function in captured):
            raise RuntimeError("py_vollib_vectorized was imported before the vollib reference functions were captured.")

    @staticmethod
    def model_arguments(model, contract):
        arguments = [contract.flag, contract.S, contract.K, contract.t, contract.r, contract.sigma]
        if model == "black_scholes_merton":
            arguments.append(contract.q)
        return arguments

    @classmethod
    def price(cls, model, contract, **changed):
        """The scalar price of `contract`, a row of a frame of contracts, with the fields `changed` replaced."""
        return cls.price_functions[model](*cls.model_arguments(model, contract._replace(**changed)))

    @classmethod
    def prices(cls, model, contracts):
        return np.array([cls.price(model, contract) for contract in contracts.itertuples()])

    @classmethod
    def numerical_greeks(cls, model, name, contracts):
        """The greek as vollib's own scalar numerical function returns it."""
        function = cls.greek_functions[model][name]
        return np.array([function(*cls.model_arguments(model, contract)) for contract in contracts.itertuples()])

    @classmethod
    def spot_finite_differences(cls, model, name, contracts):
        """
        Delta or gamma as central differences of vollib's scalar price.

        The underlying price moves by 0.01, or by 1% of itself when it is below 1.
        """
        values = []
        for contract in contracts.itertuples():
            move = 0.01 if contract.S >= 1.0 else 0.01 * contract.S
            up, middle, down = (cls.price(model, contract, S=contract.S + shift) for shift in (move, 0.0, -move))
            values.append((up - down) / (2 * move) if name == "delta" else (up - 2.0 * middle + down) / move ** 2)
        return np.array(values)

    @classmethod
    def one_day_decays(cls, model, contracts):
        """
        Theta as the change of vollib's scalar price over one day, or down to expiration when at most one
        day is left. vollib's own numerical theta is the same number with more than one day left.
        """
        day = 1.0 / 365.0
        values = []
        for contract in contracts.itertuples():
            later = cls.price(model, contract, t=contract.t - day if contract.t > day else 0.0)
            values.append(later - cls.price(model, contract))
        return np.array(values)

    @classmethod
    def volatility_finite_differences(cls, model, contracts):
        """
        Vega as central differences of vollib's scalar price, scaled to one volatility point (0.01).

        The volatility moves by 1/4096 of itself. A volatility of zero or less, below 1e-300, infinite or
        missing moves by one point, as in vollib's own numerical vega.
        """
        values = []
        for contract in contracts.itertuples():
            sigma = contract.sigma
            move = sigma / 4096.0 if 1e-300 <= sigma < np.inf else 0.01
            up, down = (cls.price(model, contract, sigma=sigma + shift) for shift in (move, -move))
            values.append((up - down) * (0.005 / move))
        return np.array(values)

    @classmethod
    def greeks(cls, model, name, contracts):
        """The value `py_vollib_vectorized` documents for each greek of contracts that have not expired."""
        if name in ("delta", "gamma"):
            return cls.spot_finite_differences(model, name, contracts)
        if name == "theta":
            return cls.one_day_decays(model, contracts)
        if name == "vega":
            return cls.volatility_finite_differences(model, contracts)
        return cls.numerical_greeks(model, name, contracts)

    @classmethod
    def implied_volatilities(cls, model, contracts, prices):
        function = cls.implied_volatility_functions[model]
        values = []
        for contract, price in zip(contracts.itertuples(), prices):
            if model == "black":
                values.append(function(price, contract.S, contract.K, contract.r, contract.t, contract.flag))
            elif model == "black_scholes":
                values.append(function(price, contract.S, contract.K, contract.t, contract.r, contract.flag))
            else:
                values.append(function(price, contract.S, contract.K, contract.t, contract.r, contract.q, contract.flag))
        return np.array(values)


class ContractGrid:
    """Deterministic option contracts shared by the tests."""

    @staticmethod
    def random(count=150, seed=2026):
        rng = np.random.default_rng(seed)
        spot = rng.uniform(20.0, 200.0, count)
        return pd.DataFrame(
            {
                "flag": np.where(rng.random(count) < 0.5, "c", "p"),
                "S": spot,
                "K": spot * np.exp(rng.normal(0.0, 0.25, count)),
                "t": rng.uniform(0.02, 2.5, count),
                "r": rng.uniform(0.0, 0.08, count),
                "sigma": rng.uniform(0.08, 0.9, count),
                "q": rng.uniform(0.0, 0.05, count),
            }
        )

    @staticmethod
    def with_times(times):
        """In, at and out of the money calls and puts for each time to expiration."""
        rows = [
            {"flag": flag, "S": 100.0, "K": strike, "t": t, "r": 0.03, "sigma": 0.25, "q": 0.01}
            for t in times
            for flag in ("c", "p")
            for strike in (90.0, 100.0, 115.0)
        ]
        return pd.DataFrame(rows)

    @staticmethod
    def branches(r=0.03, q=0.01):
        """
        Calls and puts on both sides of every branch of the pricing kernels: underlying prices around 1,
        where the move of delta and gamma changes; no time to expiration and about one day of it, where
        delta, gamma and theta change; and strikes and volatilities that reach each region of the Black
        function, from prices that are all intrinsic value to prices that are nearly the underlying price.
        """
        rows = [
            {"flag": flag, "S": S, "K": S * moneyness, "t": t, "r": r, "sigma": sigma, "q": q}
            for S in (0.004, 0.5, 0.99, 1.0, 1.01, 100.0)
            for moneyness in (0.5, 0.9, 1.0, 1.1, 2.0)
            for t in (0.0, 0.002, 1.0 / 365.0, 0.003, 0.5, 3.0)
            for sigma in (0.01, 0.2, 1.5)
            for flag in ("c", "p")
        ]
        return pd.DataFrame(rows)


    @staticmethod
    def low_volatilities():
        """
        Calls and puts around the money whose volatility is below one volatility point, and on the other
        sides of that range: no, negative and missing volatility, and one point or more. Vega moves every
        volatility from 1e-300 up by a share of itself.
        """
        below_one_point = (5e-324, 1e-300, 1e-6, 0.0005, 0.005, 0.00923, np.nextafter(0.01, 0.0))
        rows = [
            {"flag": flag, "S": 100.0, "K": 100.0 * moneyness, "t": t, "r": 0.03, "sigma": sigma, "q": 0.01}
            for sigma in (*below_one_point, 0.01, 0.02, 0.0, -0.005, np.nan)
            for moneyness in (0.9, 0.99, 1.0, 1.01, 1.1)
            for t in (0.0, 0.002, 0.63, 2.0)
            for flag in ("c", "p")
        ]
        return pd.DataFrame(rows)


class ClosedForm:
    """Greeks from the formulas of the pricing models, which this package and vollib's numerical greeks approximate."""

    @staticmethod
    def vega(model, contracts):
        """The derivative of the price with respect to the volatility, for one volatility point (0.01)."""
        S, K, t, r, sigma, q = (contracts[name].to_numpy() for name in ("S", "K", "t", "r", "sigma", "q"))
        carry = {"black": np.zeros_like(r), "black_scholes": r, "black_scholes_merton": r - q}[model]
        d1 = (np.log(S / K) + (carry + 0.5 * sigma ** 2) * t) / (sigma * np.sqrt(t))
        density = np.exp(-0.5 * d1 ** 2) / np.sqrt(2.0 * np.pi)
        return S * np.exp((carry - r) * t) * density * np.sqrt(t) * 0.01


UpstreamReference.capture()
