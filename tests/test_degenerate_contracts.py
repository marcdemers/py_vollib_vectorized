import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import py_vollib_vectorized

from tests.reference import UpstreamReference


@pytest.mark.parametrize("model", UpstreamReference.model_names)
@pytest.mark.parametrize(
    "field, value",
    [("K", 0.0), ("K", -1.0), ("S", 0.0), ("S", -1.0), ("t", -0.5),
     ("S", np.nan), ("K", np.nan), ("t", np.nan), ("r", np.nan), ("sigma", np.nan)],
)
class TestOneContractThatCannotBePriced:
    """
    A strike or underlying price that is not positive, a negative time to expiration or a missing input
    gives NaN for that contract. It does not raise for the call, and the next contract keeps its values.
    """

    regular = dict(flag="p", S=100.0, K=95.0, t=0.5, r=0.01, sigma=0.2, q=0.02)

    @classmethod
    def contracts(cls, field, value):
        frame = pd.DataFrame([cls.regular, cls.regular])
        frame.loc[0, field] = value
        return frame

    @staticmethod
    def arguments(model, frame):
        columns = [frame[name] for name in ("flag", "S", "K", "t", "r", "sigma")]
        if model == "black_scholes_merton":
            columns.append(frame["q"])
        return columns

    def test_price(self, model, field, value, upstream):
        frame = self.contracts(field, value)
        function = getattr(py_vollib_vectorized, f"vectorized_{model}")
        prices = function(*self.arguments(model, frame), return_as="numpy")
        assert np.isnan(prices[0])
        assert_allclose(prices[1], upstream.prices(model, frame.iloc[[1]])[0], rtol=1e-10)

    @pytest.mark.parametrize("greek", UpstreamReference.greek_names)
    def test_greek(self, model, field, value, greek, upstream):
        frame = self.contracts(field, value)
        function = getattr(py_vollib_vectorized, f"vectorized_{greek}")
        values = function(*self.arguments(model, frame), model=model, return_as="numpy")
        assert np.isnan(values[0])
        assert_allclose(values[1], upstream.greeks(model, greek, frame.iloc[[1]])[0], rtol=1e-6, atol=1e-9)
