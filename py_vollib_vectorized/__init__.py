#TODO AOT compilation and remove dependency on numba
import inspect
import os

from functools import partial, update_wrapper
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

from .api import get_all_greeks, price_dataframe

from .implied_volatility import vectorized_implied_volatility_black, vectorized_implied_volatility
from .greeks import delta as vectorized_delta, \
    gamma as vectorized_gamma, rho as vectorized_rho, vega as vectorized_vega, theta as vectorized_theta
from .models import vectorized_black, vectorized_black_scholes, vectorized_black_scholes_merton

try:
    __version__ = version("py_vollib_vectorized")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    'price_dataframe',
    'get_all_greeks',
    'vectorized_implied_volatility_black',
    'vectorized_implied_volatility',
    'vectorized_delta',
    'vectorized_gamma',
    'vectorized_rho',
    'vectorized_vega',
    'vectorized_theta',
    'vectorized_black',
    'vectorized_black_scholes',
    'vectorized_black_scholes_merton',
    'patch_vollib',
    'unpatch_vollib',
    '__version__'
]




class repr_partial(partial):
    # The arguments that the replaced `vollib` function names differently: {name in vollib: name in this package}.
    vollib_names = {}

    def __call__(self, /, *args, **keywords):
        for vollib_name, name in self.vollib_names.items():
            if vollib_name in keywords:
                if name in keywords:
                    raise TypeError(f"{self.__name__}() got the argument {name!r} twice, also as {vollib_name!r}")
                keywords[name] = keywords.pop(vollib_name)
        return super().__call__(*args, **keywords)

    def vollib_signature(self):
        """The signature of the vectorized function, with the arguments named as in the replaced `vollib` function."""
        shown_names = {name: vollib_name for vollib_name, name in self.vollib_names.items()}
        signature = inspect.signature(self.func)
        return signature.replace(parameters=[p.replace(name=shown_names.get(p.name, p.name))
                                             for p in signature.parameters.values()])

    def __repr__(self):
        return "Vectorized implementation of <{fn}({args}{kwargs})>".format(fn=self.func.__name__.replace("vectorized_", ""),
                                                          args=", ".join(repr(a) for a in self.args),
                                                          kwargs=", ".join(
                                                              [p.name for p in self.vollib_signature().parameters.values() if
                                                               p.kind == p.POSITIONAL_OR_KEYWORD] +
                                                              [str(k) + "=" + str(v) for k, v in self.keywords.items()]
                                                          )
                                                          )


try:
    import vollib  # noqa: F401
except ImportError:
    raise ImportError("You must have vollib installed to use this library.")


class VollibPatch:
    """
    The monkey-patch of `vollib`: its scalar pricing, implied volatility and numerical greek functions,
    replaced in their modules by the vectorized functions of this package, and put back.
    """

    environment_variable = "PY_VOLLIB_VECTORIZED_PATCH_VOLLIB"
    values_that_disable = ("0", "false", "no", "off")
    prices = {
        "black": vectorized_black,
        "black_scholes": vectorized_black_scholes,
        "black_scholes_merton": vectorized_black_scholes_merton,
    }
    greeks = {
        "delta": vectorized_delta,
        "gamma": vectorized_gamma,
        "rho": vectorized_rho,
        "theta": vectorized_theta,
        "vega": vectorized_vega,
    }
    scalar_functions = {}
    # vollib calls the underlying price of the Black model `F`, and the price of its implied volatility
    # `discounted_option_price`. The patched functions take these names as well, for calls by keyword.
    vollib_names = {
        "vollib.black.implied_volatility": {"discounted_option_price": "price"},
        "vollib.black.greeks.numerical": {"F": "S"},
    }

    @classmethod
    def replacements(cls):
        """Yields the module and the name of each patched function, its vectorized function and the model it is bound to."""
        for model, price in cls.prices.items():
            implied_volatility = vectorized_implied_volatility_black if model == "black" else vectorized_implied_volatility
            yield f"vollib.{model}.implied_volatility", "implied_volatility", implied_volatility, {"model": model}
            for name, greek in cls.greeks.items():
                yield f"vollib.{model}.greeks.numerical", name, greek, {"model": model}
            yield f"vollib.{model}", model, price, {}

    @classmethod
    def apply(cls):
        for module_name, name, vectorized, keywords in cls.replacements():
            namespace = import_module(module_name).__dict__
            if isinstance(namespace[name], repr_partial):
                continue
            cls.scalar_functions[module_name, name] = namespace[name]
            patched = update_wrapper(repr_partial(vectorized, **keywords), vectorized)
            patched.vollib_names = cls.vollib_names.get(module_name, {})
            # inspect.signature, help() and editors read this, where they would follow __wrapped__ to the names
            # of the vectorized function.
            patched.__signature__ = patched.vollib_signature()
            namespace[name] = patched

    @classmethod
    def restore(cls):
        for (module_name, name), scalar in cls.scalar_functions.items():
            import_module(module_name).__dict__[name] = scalar
        cls.scalar_functions.clear()

    @classmethod
    def is_wanted_on_import(cls):
        return os.environ.get(cls.environment_variable, "1").strip().lower() not in cls.values_that_disable


def patch_vollib():
    """
    Replace the scalar functions of `vollib` by the vectorized functions of this package, for the whole process.

    The prices, implied volatilities and numerical greeks of the `black`, `black_scholes` and
    `black_scholes_merton` modules of `vollib` (and of its deprecated `py_vollib` alias) then accept lists,
    arrays and Series, and return a :obj:`pd.DataFrame` unless `return_as` says otherwise.
    Importing `py_vollib_vectorized` calls this function, unless the environment variable
    `PY_VOLLIB_VECTORIZED_PATCH_VOLLIB` is set to `0`. Calling it again changes nothing.
    A name that another module bound with `from vollib... import ...` before the patch keeps the scalar function.

    >>> import py_vollib_vectorized
    >>> import vollib.black_scholes
    >>> py_vollib_vectorized.patch_vollib()
    >>> vollib.black_scholes.black_scholes
    Vectorized implementation of <black_scholes(flag, S, K, t, r, sigma)>
    """
    VollibPatch.apply()


def unpatch_vollib():
    """
    Put back the scalar functions of `vollib` that :func:`patch_vollib` replaced.

    Use it when other code of the same process expects the scalar functions, which return a float.
    The vectorized functions of this package, such as `vectorized_black_scholes`, do not need the patch.
    A name that another module bound with `from vollib... import ...` while the patch was applied keeps
    the vectorized function. To never apply the patch, set the environment variable
    `PY_VOLLIB_VECTORIZED_PATCH_VOLLIB` to `0` before the first import of `py_vollib_vectorized`.

    >>> import py_vollib_vectorized
    >>> import vollib.black_scholes
    >>> py_vollib_vectorized.unpatch_vollib()
    >>> print(vollib.black_scholes.black_scholes('c', 100, 90, 0.5, 0.01, 0.2))
    12.11158143496968
    >>> py_vollib_vectorized.patch_vollib()
    >>> vollib.black_scholes.black_scholes('c', 100, 90, 0.5, 0.01, 0.2, return_as='numpy')
    array([12.11158143])
    """
    VollibPatch.restore()


if VollibPatch.is_wanted_on_import():
    patch_vollib()
