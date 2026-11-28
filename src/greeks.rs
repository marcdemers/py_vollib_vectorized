//! Numerical greeks by finite differences of the model price, a port of
//! `py_vollib_vectorized._numerical_greeks`, and their expressions.

use polars::prelude::*;
use pyo3_polars::derive::{polars_expr, CallerContext};

use crate::models::{black_scholes, black_scholes_merton, discounted_black, PricingModel};
use crate::numba_semantics::py_min;
use crate::utils::{Contracts, ModelKwargs, Row};

/// One option contract. `b` is the cost of carry: 0 for Black, `r` for Black-Scholes and `r - q` for
/// Black-Scholes-Merton.
#[derive(Clone, Copy)]
struct Contract {
    model: PricingModel,
    flag: f64,
    s: f64,
    k: f64,
    t: f64,
    r: f64,
    sigma: f64,
    b: f64,
}

impl Contract {
    const NAMES: [&'static str; 5] = ["delta", "gamma", "theta", "rho", "vega"];
    const DAY: f64 = 1.0 / 365.0;

    fn new(model: PricingModel, row: &Row) -> Self {
        let [flag, s, k, t, r, sigma, q] = *row;
        let b = match model {
            PricingModel::Black => 0.0,
            PricingModel::BlackScholes => r,
            PricingModel::BlackScholesMerton => r - q,
        };
        Self {
            model,
            flag,
            s,
            k,
            t,
            r,
            sigma,
            b,
        }
    }

    fn price(&self) -> f64 {
        match self.model {
            PricingModel::Black => discounted_black(self.flag, self.s, self.k, self.t, self.r, self.sigma),
            PricingModel::BlackScholes => black_scholes(self.flag, self.s, self.k, self.t, self.r, self.sigma),
            PricingModel::BlackScholesMerton => {
                black_scholes_merton(self.flag, self.s, self.k, self.t, self.r, self.sigma, self.r - self.b)
            },
        }
    }

    fn price_at_spot(&self, s: f64) -> f64 {
        Self { s, ..*self }.price()
    }

    /// The move in the underlying price used for delta and gamma: 0.01, or 1% of the underlying price
    /// when that is smaller, which is the case for underlying prices below 1.
    fn spot_move(&self) -> f64 {
        py_min(0.01, 0.01 * self.s)
    }

    fn central_difference(up: f64, down: f64, step: f64) -> f64 {
        (up - down) / (2.0 * step)
    }

    fn second_difference(up: f64, middle: f64, down: f64, step: f64) -> f64 {
        (up - 2.0 * middle + down) / (step * step)
    }

    fn delta_at_expiration(&self) -> f64 {
        let call = self.flag > 0.0;
        if self.s == self.k {
            if call {
                0.5
            } else {
                -0.5
            }
        } else if self.s > self.k {
            if call {
                1.0
            } else {
                0.0
            }
        } else if call {
            0.0
        } else {
            -1.0
        }
    }

    fn gamma_at_expiration(&self) -> f64 {
        if self.s == self.k {
            f64::INFINITY
        } else {
            0.0
        }
    }

    fn delta(&self) -> f64 {
        if self.t == 0.0 {
            return self.delta_at_expiration();
        }
        let step = self.spot_move();
        Self::central_difference(
            self.price_at_spot(self.s + step),
            self.price_at_spot(self.s - step),
            step,
        )
    }

    fn gamma(&self) -> f64 {
        if self.t == 0.0 {
            return self.gamma_at_expiration();
        }
        let step = self.spot_move();
        Self::second_difference(
            self.price_at_spot(self.s + step),
            self.price(),
            self.price_at_spot(self.s - step),
            step,
        )
    }

    /// The change of `price`, the price of the contract, over one day, or down to expiration when
    /// at most one day is left, which is 0 at expiration.
    fn theta_from(&self, price: f64) -> f64 {
        let t = if self.t <= Self::DAY { 0.0 } else { self.t - Self::DAY };
        Self { t, ..*self }.price() - price
    }

    fn theta(&self) -> f64 {
        self.theta_from(self.price())
    }

    fn price_at_volatility(&self, sigma: f64) -> f64 {
        Self { sigma, ..*self }.price()
    }

    /// The change of the price for one volatility point, 0.01: half the difference of the prices
    /// one point above and one point below the volatility. A volatility below one point cannot
    /// fall by one point, so it moves by 1/4096 of itself, and the difference is scaled to one
    /// point. A volatility below 1e-300 is no volatility, and moves by one point like zero does.
    fn vega(&self) -> f64 {
        let (step, scale) = if (1e-300..0.01).contains(&self.sigma) {
            let step = self.sigma / 4096.0;
            (step, 0.005 / step)
        } else {
            (0.01, 0.5)
        };
        (self.price_at_volatility(self.sigma + step) - self.price_at_volatility(self.sigma - step)) * scale
    }

    fn rho(&self) -> f64 {
        let up = Self {
            r: self.r + 0.01,
            b: self.b + 0.01,
            ..*self
        };
        let down = Self {
            r: self.r - 0.01,
            b: self.b - 0.01,
            ..*self
        };
        (up.price() - down.price()) / 2.0
    }

    /// The five greeks in the order of `NAMES`, from eight prices instead of the eleven that the
    /// five single functions take together.
    fn greeks(&self) -> [f64; 5] {
        let price = self.price();
        let (delta, gamma) = if self.t == 0.0 {
            (self.delta_at_expiration(), self.gamma_at_expiration())
        } else {
            let step = self.spot_move();
            let up = self.price_at_spot(self.s + step);
            let down = self.price_at_spot(self.s - step);
            (
                Self::central_difference(up, down, step),
                Self::second_difference(up, price, down, step),
            )
        };
        [delta, gamma, self.theta_from(price), self.rho(), self.vega()]
    }

    fn series(
        inputs: &[Series],
        context: CallerContext,
        kwargs: ModelKwargs,
        greek: impl Fn(&Self) -> f64 + Sync,
    ) -> PolarsResult<Series> {
        let model = kwargs.model;
        let contracts = Contracts::new(inputs, model, 0, kwargs.parallel && !context.parallel())?;
        Ok(contracts.float_series(|row| greek(&Self::new(model, row))))
    }
}

fn all_greeks_field(inputs: &[Field]) -> PolarsResult<Field> {
    let fields = Contract::NAMES
        .iter()
        .map(|name| Field::new((*name).into(), DataType::Float64))
        .collect();
    Ok(Field::new(inputs[0].name().clone(), DataType::Struct(fields)))
}

#[polars_expr(output_type=Float64)]
fn pl_delta(inputs: &[Series], context: CallerContext, kwargs: ModelKwargs) -> PolarsResult<Series> {
    Contract::series(inputs, context, kwargs, Contract::delta)
}

#[polars_expr(output_type=Float64)]
fn pl_gamma(inputs: &[Series], context: CallerContext, kwargs: ModelKwargs) -> PolarsResult<Series> {
    Contract::series(inputs, context, kwargs, Contract::gamma)
}

#[polars_expr(output_type=Float64)]
fn pl_theta(inputs: &[Series], context: CallerContext, kwargs: ModelKwargs) -> PolarsResult<Series> {
    Contract::series(inputs, context, kwargs, Contract::theta)
}

#[polars_expr(output_type=Float64)]
fn pl_rho(inputs: &[Series], context: CallerContext, kwargs: ModelKwargs) -> PolarsResult<Series> {
    Contract::series(inputs, context, kwargs, Contract::rho)
}

#[polars_expr(output_type=Float64)]
fn pl_vega(inputs: &[Series], context: CallerContext, kwargs: ModelKwargs) -> PolarsResult<Series> {
    Contract::series(inputs, context, kwargs, Contract::vega)
}

#[polars_expr(output_type_func=all_greeks_field)]
fn pl_all_greeks(inputs: &[Series], context: CallerContext, kwargs: ModelKwargs) -> PolarsResult<Series> {
    let model = kwargs.model;
    let contracts = Contracts::new(inputs, model, 0, kwargs.parallel && !context.parallel())?;
    contracts.struct_series(Contract::NAMES, |row| Contract::new(model, row).greeks())
}
