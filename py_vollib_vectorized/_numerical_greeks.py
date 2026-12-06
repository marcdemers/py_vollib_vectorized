"""
Numerical greeks by finite differences of the model price, as in vollib's ``greeks.numerical`` modules.

Every kernel takes the pricing model, then one array per contract field. ``bs`` is the cost of carry:
0 for Black, ``r`` for Black-Scholes and ``r - q`` for Black-Scholes-Merton.
"""
import numpy as np

from py_vollib_vectorized.util.data_format import PandasResult, _preprocess_flags, maybe_format_data_and_broadcast
from py_vollib_vectorized.util.jit_helper import maybe_jit
from ._model_calls import PricingModel, discounted_black, black_scholes, black_scholes_merton


@maybe_jit()
def _model_price(model, flag, S, K, t, r, sigma, b):
    if model == PricingModel.BLACK:
        return discounted_black(flag, S, K, t, r, sigma)
    if model == PricingModel.BLACK_SCHOLES:
        return black_scholes(flag, S, K, t, r, sigma)
    return black_scholes_merton(flag, S, K, t, r, sigma, r - b)


@maybe_jit()
def _spot_bump(S):
    """
    The move in the underlying price used for delta and gamma: 0.01, or 1% of the underlying price
    when that is smaller, which is the case for underlying prices below 1. A move of 0.01 would be
    a large share of such a price, or would make it zero or negative.
    """
    return min(0.01, 0.01 * S)


@maybe_jit()
def numerical_delta(model, flags, Ss, Ks, ts, rs, sigmas, bs):
    deltas = np.empty(len(flags))
    for i, (flag, S, K, t, r, sigma, b) in enumerate(zip(flags, Ss, Ks, ts, rs, sigmas, bs)):
        if t == 0.0:
            if S == K:
                deltas[i] = 0.5 if flag > 0 else -0.5
            elif S > K:
                deltas[i] = 1.0 if flag > 0 else 0.0
            else:
                deltas[i] = 0.0 if flag > 0 else -1.0
        else:
            dS = _spot_bump(S)
            deltas[i] = (_model_price(model, flag, S + dS, K, t, r, sigma, b)
                         - _model_price(model, flag, S - dS, K, t, r, sigma, b)) / (2 * dS)
    return deltas


@maybe_jit()
def numerical_theta(model, flags, Ss, Ks, ts, rs, sigmas, bs):
    """
    The change of the price over one day, or down to expiration when at most one day is left: 0 at
    expiration. vollib stops 0.00001 years before expiration instead, so its theta is positive at
    expiration and just before it.
    """
    thetas = np.empty(len(flags))
    for i, (flag, S, K, t, r, sigma, b) in enumerate(zip(flags, Ss, Ks, ts, rs, sigmas, bs)):
        if t <= 1. / 365.:
            thetas[i] = (_model_price(model, flag, S, K, 0.0, r, sigma, b)
                         - _model_price(model, flag, S, K, t, r, sigma, b))
        else:
            thetas[i] = (_model_price(model, flag, S, K, t - 1. / 365., r, sigma, b)
                         - _model_price(model, flag, S, K, t, r, sigma, b))
    return thetas


@maybe_jit()
def numerical_vega(model, flags, Ss, Ks, ts, rs, sigmas, bs):
    """
    The change of the price for one volatility point, 0.01: the difference of the prices just above and
    just below the volatility, which moves by 1/4096 of itself, scaled to one point. Wider moves are wrong
    away from the money and at low volatilities: a move of one point up and down, as in vollib, cannot be
    taken below one point and is off by more than 1% for most contracts away from the money with a
    volatility below 5%, and half the volatility left errors of up to 53% on real contracts. A volatility
    below 1e-300 is no volatility, and moves by one point like zero does, and so does an infinite volatility.
    """
    vegas = np.empty(len(flags))
    for i, (flag, S, K, t, r, sigma, b) in enumerate(zip(flags, Ss, Ks, ts, rs, sigmas, bs)):
        if 1e-300 <= sigma < np.inf:
            dsigma = sigma / 4096.
            scale = 0.005 / dsigma
        else:
            dsigma = 0.01
            scale = 0.5
        vegas[i] = (_model_price(model, flag, S, K, t, r, sigma + dsigma, b)
                    - _model_price(model, flag, S, K, t, r, sigma - dsigma, b)) * scale
    return vegas


@maybe_jit()
def numerical_rho(model, flags, Ss, Ks, ts, rs, sigmas, bs):
    rhos = np.empty(len(flags))
    for i, (flag, S, K, t, r, sigma, b) in enumerate(zip(flags, Ss, Ks, ts, rs, sigmas, bs)):
        rhos[i] = (_model_price(model, flag, S, K, t, r + 0.01, sigma, b + 0.01)
                   - _model_price(model, flag, S, K, t, r - 0.01, sigma, b - 0.01)) / 2.
    return rhos


@maybe_jit()
def numerical_gamma(model, flags, Ss, Ks, ts, rs, sigmas, bs):
    gammas = np.empty(len(flags))
    for i, (flag, S, K, t, r, sigma, b) in enumerate(zip(flags, Ss, Ks, ts, rs, sigmas, bs)):
        if t == 0:
            gammas[i] = np.inf if S == K else 0.0
        else:
            dS = _spot_bump(S)
            gammas[i] = (_model_price(model, flag, S + dS, K, t, r, sigma, b)
                         - 2. * _model_price(model, flag, S, K, t, r, sigma, b)
                         + _model_price(model, flag, S - dS, K, t, r, sigma, b)) / dS ** 2.
    return gammas


class NumericalGreek:
    """One greek of the public API. Subclasses name the greek and its kernel."""

    name = None
    kernel = None

    @staticmethod
    def kernel_arguments(flag, S, K, t, r, sigma, q, model, dtype):
        """
        Returns the arguments shared by every greek kernel: the pricing model, then the contract arrays
        broadcast to one length, ending with the cost of carry of the model.
        """
        pricing_model = PricingModel.from_name(model)
        flag = _preprocess_flags(flag, dtype=dtype)
        if pricing_model is PricingModel.BLACK_SCHOLES_MERTON:
            if q is None:
                raise ValueError("Must pass a `q` to black scholes merton model (annualized continuous dividend yield).")
            flag, S, K, t, r, sigma, q = maybe_format_data_and_broadcast(flag, S, K, t, r, sigma, q, dtype=dtype)
            b = r - q
        else:
            flag, S, K, t, r, sigma = maybe_format_data_and_broadcast(flag, S, K, t, r, sigma, dtype=dtype)
            b = r if pricing_model is PricingModel.BLACK_SCHOLES else np.zeros_like(r)
        return pricing_model, flag, S, K, t, r, sigma, b

    @classmethod
    def evaluate(cls, flag, S, K, t, r, sigma, q, model, return_as, dtype):
        values = cls.kernel(*cls.kernel_arguments(flag, S, K, t, r, sigma, q, model, dtype))
        return PandasResult.series(values, cls.name, return_as, (flag, S, K, t, r, sigma, q))


class Delta(NumericalGreek):
    name = "delta"
    kernel = staticmethod(numerical_delta)


class Gamma(NumericalGreek):
    name = "gamma"
    kernel = staticmethod(numerical_gamma)


class Theta(NumericalGreek):
    name = "theta"
    kernel = staticmethod(numerical_theta)


class Rho(NumericalGreek):
    name = "rho"
    kernel = staticmethod(numerical_rho)


class Vega(NumericalGreek):
    name = "vega"
    kernel = staticmethod(numerical_vega)
