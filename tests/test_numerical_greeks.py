import numpy as np
import pytest
from numpy.testing import assert_allclose

from py_vollib_vectorized import get_all_greeks, vectorized_delta


class TestBlackModel:
    def test_delta_from_one_element_lists(self, upstream):
        """The call reported in issue #28."""
        delta = vectorized_delta([1], [100], [100], [0.2], [0.02], [0.2], model="black", return_as="numpy")
        black = upstream.price_functions["black"]
        expected = (black("c", 100.01, 100, 0.2, 0.02, 0.2) - black("c", 99.99, 100, 0.2, 0.02, 0.2)) / 0.02
        assert_allclose(delta, [expected], rtol=1e-9)

    def test_greeks_discount_the_forward_instead_of_growing_the_spot(self):
        """With r > 0 the Black delta of a deep in the money call is exp(-r t), not 1."""
        delta = vectorized_delta("c", 100.0, 1.0, 2.0, 0.05, 0.2, model="black", return_as="numpy")
        assert_allclose(delta, [np.exp(-0.05 * 2.0)], rtol=1e-9)
        everything = get_all_greeks("c", 100.0, 1.0, 2.0, 0.05, 0.2, model="black", return_as="dict")
        assert_allclose(everything["delta"], delta, rtol=0, atol=0)


def test_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="Model must be one of"):
        vectorized_delta("c", 100.0, 95.0, 0.5, 0.01, 0.2, model="bachelier")
    with pytest.raises(ValueError, match="Model must be one of"):
        get_all_greeks("c", 100.0, 95.0, 0.5, 0.01, 0.2, model="bachelier")
