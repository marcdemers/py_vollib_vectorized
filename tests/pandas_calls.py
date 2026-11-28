import py_vollib_vectorized
from py_vollib_vectorized import get_all_greeks, vectorized_implied_volatility, vectorized_implied_volatility_black


class VectorizedCalls:
    """Calls the vectorized API with the contract columns each pricing model needs."""

    price_functions = {
        "black": py_vollib_vectorized.vectorized_black,
        "black_scholes": py_vollib_vectorized.vectorized_black_scholes,
        "black_scholes_merton": py_vollib_vectorized.vectorized_black_scholes_merton,
    }

    @staticmethod
    def dividend(model, contracts):
        return contracts["q"] if model == "black_scholes_merton" else None

    @classmethod
    def prices(cls, model, contracts, return_as="numpy"):
        arguments = [contracts[column] for column in ("flag", "S", "K", "t", "r", "sigma")]
        if model == "black_scholes_merton":
            arguments.append(contracts["q"])
        return cls.price_functions[model](*arguments, return_as=return_as)

    @classmethod
    def implied_volatilities(cls, model, contracts, prices, on_error="warn", return_as="numpy"):
        if model == "black":
            return vectorized_implied_volatility_black(
                prices, contracts["S"], contracts["K"], contracts["r"], contracts["t"], contracts["flag"],
                on_error=on_error, return_as=return_as,
            )
        return vectorized_implied_volatility(
            prices, contracts["S"], contracts["K"], contracts["t"], contracts["r"], contracts["flag"],
            q=cls.dividend(model, contracts), model=model, on_error=on_error, return_as=return_as,
        )

    @classmethod
    def greek(cls, model, name, contracts, return_as="numpy"):
        function = getattr(py_vollib_vectorized, f"vectorized_{name}")
        return function(
            contracts["flag"], contracts["S"], contracts["K"], contracts["t"], contracts["r"], contracts["sigma"],
            cls.dividend(model, contracts), model=model, return_as=return_as,
        )

    @classmethod
    def all_greeks(cls, model, contracts, return_as="dict"):
        return get_all_greeks(
            contracts["flag"], contracts["S"], contracts["K"], contracts["t"], contracts["r"], contracts["sigma"],
            cls.dividend(model, contracts), model=model, return_as=return_as,
        )
