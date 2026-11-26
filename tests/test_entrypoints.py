from pathlib import Path
from unittest import TestCase
import json
import pandas as pd, numpy as np
from numpy.testing import assert_array_almost_equal

from tests.reference import UpstreamReference

from py_vollib_vectorized import greeks as vectorized_greeks
from py_vollib_vectorized.implied_volatility import vectorized_implied_volatility

from py_vollib_vectorized.models import vectorized_black_scholes, vectorized_black_scholes_merton

from py_vollib_vectorized.api import get_all_greeks, price_dataframe

class Test(TestCase):
    def setUp(self) -> None:
        with open(Path(__file__).parent / "test_data_py_vollib.json", "rb") as f:
            d = json.load(f)
            self.test_df = pd.DataFrame(d["data"], index=d["index"], columns=d["columns"])
            self.test_df_calls = self.test_df.copy()
            self.test_df_calls["flag"] = "c"
            self.test_df_calls["q"] = 0
            self.test_df_puts = self.test_df.copy()
            self.test_df_puts["flag"] = "p"
            self.test_df_puts["q"] = 0

    def test_implied_volatility_vectorized(self):
        # Call
        ivs = vectorized_implied_volatility(
            price=vectorized_black_scholes(self.test_df_calls["flag"],
                                           self.test_df_calls["S"],
                                           self.test_df_calls["K"],
                                           self.test_df_calls["t"],
                                           self.test_df_calls["R"],
                                           self.test_df_calls["v"]),
            # price=self.test_df_puts["bs_put"].values,  # current option price
            S=self.test_df_calls["S"].values,  # underlying asset price
            K=self.test_df_calls["K"].values,  # strike
            t=self.test_df_calls["t"].values,  # normalized days to expiration
            r=self.test_df_calls["R"].values,  # interest free rate
            flag=self.test_df_calls["flag"].values,  # call or put
        )

        true_sigmas = self.test_df_calls["v"].values.ravel()
        pred_sigmas = ivs.values.ravel()
        test_array = np.isclose(true_sigmas, pred_sigmas, atol=1e-2)
        test_array[~test_array] = pred_sigmas[~test_array] == 0
        self.assertTrue(all(test_array))

        # Put

        ivs = vectorized_implied_volatility(
            price=vectorized_black_scholes(self.test_df_puts["flag"],
                                           self.test_df_puts["S"],
                                           self.test_df_puts["K"],
                                           self.test_df_puts["t"],
                                           self.test_df_puts["R"],
                                           self.test_df_puts["v"]).values,
            # price=self.test_df_puts["bs_put"].values,  # current option price
            S=self.test_df_puts["S"].values,  # underlying asset price
            K=self.test_df_puts["K"].values,  # strike
            t=self.test_df_puts["t"].values,  # normalized days to expiration
            r=self.test_df_puts["R"].values,  # interest free rate
            flag=self.test_df_puts["flag"].values,  # call or put
        )

        true_sigmas = self.test_df_puts["v"].values.ravel()
        pred_sigmas = ivs.values.ravel()
        test_array = np.isclose(true_sigmas, pred_sigmas, atol=1e-2)
        test_array[~test_array] = pred_sigmas[~test_array] == 0
        self.assertTrue(all(test_array))

    def test_black_scholes_vectorized(self):
        prices = vectorized_black_scholes(
            sigma=self.test_df_calls["v"].values,  # current option price
            S=self.test_df_calls["S"].values,  # underlying asset price
            K=self.test_df_calls["K"].values,  # strike
            t=self.test_df_calls["t"].values,  # normalized days to expiration
            r=self.test_df_calls["R"].values,  # interest free rate
            flag=self.test_df_calls["flag"].values,  # call or put
        )

        # returns None when conditions matches
        self.assertIsNone(
            assert_array_almost_equal(self.test_df_calls["bs_call"].values.ravel(), prices.values.ravel()))

        prices = vectorized_black_scholes(
            sigma=self.test_df_puts["v"].values,  # current option price
            S=self.test_df_puts["S"].values,  # underlying asset price
            K=self.test_df_puts["K"].values,  # strike
            t=self.test_df_puts["t"].values,  # normalized days to expiration
            r=self.test_df_puts["R"].values,  # interest free rate
            flag=self.test_df_puts["flag"].values,  # call or put
        )

        # returns None when conditions matches
        self.assertIsNone(assert_array_almost_equal(self.test_df_puts["bs_put"].values.ravel(), prices.values.ravel()))

    def test_black_scholes_merton_vectorized(self):
        prices = vectorized_black_scholes_merton(
            sigma=self.test_df_calls["v"].values,  # current option price
            S=self.test_df_calls["S"].values,  # underlying asset price
            K=self.test_df_calls["K"].values,  # strike
            t=self.test_df_calls["t"].values,  # normalized days to expiration
            r=self.test_df_calls["R"].values,  # interest free rate
            flag=self.test_df_calls["flag"].values,  # call or put
            q=self.test_df_calls["q"].values
        )

        # returns None when conditions matches
        self.assertIsNone(
            assert_array_almost_equal(self.test_df_calls["bs_call"].values.ravel(), prices.values.ravel()))

        prices = vectorized_black_scholes_merton(
            sigma=self.test_df_puts["v"].values,  # current option price
            S=self.test_df_puts["S"].values,  # underlying asset price
            K=self.test_df_puts["K"].values,  # strike
            t=self.test_df_puts["t"].values,  # normalized days to expiration
            r=self.test_df_puts["R"].values,  # interest free rate
            flag=self.test_df_puts["flag"].values,  # call or put
            q=self.test_df_puts["q"].values
        )

        # returns None when conditions matches
        self.assertIsNone(assert_array_almost_equal(self.test_df_puts["bs_put"].values.ravel(), prices.values.ravel()))


    def test_api_get_all_greeks(self):
        # Calls
        greeks_dataframe = get_all_greeks(
            sigma=self.test_df_calls["v"].values,  # current option price
            S=self.test_df_calls["S"].values,  # underlying asset price
            K=self.test_df_calls["K"].values,  # strike
            t=self.test_df_calls["t"].values,  # normalized days to expiration
            r=self.test_df_calls["R"].values,  # interest free rate
            flag=self.test_df_calls["flag"].values,  # call or put
        )

        self.assertIsNone(assert_array_almost_equal(greeks_dataframe["delta"], self.test_df_calls["CD"]))
        self.assertIsNone(assert_array_almost_equal(greeks_dataframe["gamma"], self.test_df_calls["CG"]))
        self.assertIsNone(assert_array_almost_equal(greeks_dataframe["vega"], self.test_df_calls["CV"] * .01, decimal=3))

        # Puts
        greeks_dataframe = get_all_greeks(
            sigma=self.test_df_puts["v"].values,  # current option price
            S=self.test_df_puts["S"].values,  # underlying asset price
            K=self.test_df_puts["K"].values,  # strike
            t=self.test_df_puts["t"].values,  # normalized days to expiration
            r=self.test_df_puts["R"].values,  # interest free rate
            flag=self.test_df_puts["flag"].values,  # call or put
        )

        self.assertIsNone(assert_array_almost_equal(greeks_dataframe["delta"], self.test_df_puts["PD"]))
        self.assertIsNone(assert_array_almost_equal(greeks_dataframe["gamma"], self.test_df_puts["PG"]))
        self.assertIsNone(assert_array_almost_equal(greeks_dataframe["vega"], self.test_df_puts["PV"] * .01, decimal=3))

    def test_api_get_all_greeks_as_json(self):
        contract = dict(flag=["c", "p"], S=95, K=[100, 90], t=.2, r=.2, sigma=.2)

        greeks_json = json.loads(get_all_greeks(**contract, return_as="json"))
        greeks_dict = get_all_greeks(**contract, return_as="dict")

        self.assertEqual(list(greeks_json), ["delta", "gamma", "theta", "rho", "vega"])
        for greek, values in greeks_dict.items():
            self.assertEqual(greeks_json[greek], values.tolist())

    def test_api_price_dataframe(self):
        for model in ["black", "black_scholes", "black_scholes_merton"]:
            for what_to_test in ["sigma", "price", "sigma_price"]:
                resulting_df = price_dataframe(self.test_df_puts,
                                               flag_col='flag',
                                               underlying_price_col='S',
                                               strike_col='K',
                                               annualized_tte_col='t',
                                               riskfree_rate_col='R',
                                               sigma_col='v' if "sigma" in what_to_test else None,
                                               model=model,
                                               inplace=False,
                                               dividend_col='q',
                                               price_col='bs_put' if "price" in what_to_test else None
                                               )
                if "sigma" not in what_to_test:
                    self.assertTrue("IV" in resulting_df.columns)
                if "price" not in what_to_test:
                    self.assertTrue("Price" in resulting_df.columns)
                self.assertTrue("delta" in resulting_df.columns)
                self.assertTrue("gamma" in resulting_df.columns)
                self.assertTrue("theta" in resulting_df.columns)
                self.assertTrue("vega" in resulting_df.columns)
                self.assertTrue("rho" in resulting_df.columns)

    def test_validity_greeks(self):
        data = pd.read_csv(Path(__file__).parent / "fake_data.csv")
        contracts = pd.DataFrame({
            "flag": data["Flag"],  # call or put
            "S": data["Px"],  # underlying asset price
            "K": data["Strike"],  # strike
            "t": data["Annualized Time To Expiration"],  # normalized days to expiration
            "r": data["Interest Free Rate"],  # interest free rate
        })
        contracts["sigma"] = vectorized_implied_volatility(
            price=data["MidPx"],  # current option price
            S=contracts["S"],
            K=contracts["K"],
            t=contracts["t"],
            r=contracts["r"],
            flag=contracts["flag"],
            return_as="numpy",
        )

        self.assertFalse(contracts["sigma"].isna().any())
        self.assertIsNone(assert_array_almost_equal(
            contracts["sigma"],
            UpstreamReference.implied_volatilities("black_scholes", contracts, data["MidPx"]),
            decimal=12))

        for greek in UpstreamReference.greek_names:
            my_greeks = getattr(vectorized_greeks, greek)(
                flag=contracts["flag"],
                S=contracts["S"],
                K=contracts["K"],
                t=contracts["t"],
                r=contracts["r"],
                sigma=contracts["sigma"],
                return_as="numpy",
            )
            self.assertIsNone(assert_array_almost_equal(
                my_greeks, UpstreamReference.greeks("black_scholes", greek, contracts), decimal=9))

    def test_implied_volatility_broadcasting(self):
        for i in range(6):
            ivs = vectorized_implied_volatility(
                price=np.repeat([0.10], 2) if i == 0 else 0.10,
                S=np.repeat([30], 2) if i == 1 else 30,  # underlying asset price
                K=np.repeat([30], 2) if i == 2 else 30,  # strike
                t=np.repeat([10/365.], 2) if i == 3 else 10/365.,  # normalized days to expiration
                r=np.repeat([0.05], 2) if i == 4 else 0.05,  # interest free rate
                flag=np.repeat(["c"], 2) if i == 5 else "c",  # call or put
                return_as="numpy"
            )

            self.assertTrue(ivs[0] == ivs[1])

    def test_greeks_broadcasting(self):
        for i in range(6):
            greeks_dataframe = get_all_greeks(
                sigma=np.repeat([0.10], 2) if i == 0 else 0.10,
                S=np.repeat([30], 2) if i == 1 else 30,  # underlying asset price
                K=np.repeat([30], 2) if i == 2 else 30,  # strike
                t=np.repeat([10 / 365.], 2) if i == 3 else 10 / 365.,  # normalized days to expiration
                r=np.repeat([0.05], 2) if i == 4 else 0.05,  # interest free rate
                flag=np.repeat(["c"], 2) if i == 5 else "c",  # call or put
                return_as="numpy"
            )

            self.assertEqual(list(greeks_dataframe), ["delta", "gamma", "theta", "rho", "vega"])
            for greek in greeks_dataframe.values():
                self.assertEqual(greek.shape, (2,))
                self.assertTrue(greek[0] == greek[1])