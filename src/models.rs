//! The three pricing models, a port of `py_vollib_vectorized._model_calls`, and their expressions.

use polars::prelude::*;
use pyo3_polars::derive::{polars_expr, CallerContext};
use serde::Deserialize;

use crate::lets_be_rational::black::normalised_black;
use crate::numba_semantics::np_maximum;
use crate::utils::{Contracts, ParallelKwargs};

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum PricingModel {
    Black,
    BlackScholes,
    BlackScholesMerton,
}

impl PricingModel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Black => "black",
            Self::BlackScholes => "black_scholes",
            Self::BlackScholesMerton => "black_scholes_merton",
        }
    }

    /// The number of inputs of an expression of the model: the dividend yield comes last and only
    /// Black-Scholes-Merton takes one.
    pub fn input_count(self) -> usize {
        match self {
            Self::BlackScholesMerton => Contracts::WIDTH,
            _ => Contracts::WIDTH - 1,
        }
    }

    fn prices(self, inputs: &[Series], context: CallerContext, kwargs: ParallelKwargs) -> PolarsResult<Series> {
        let contracts = Contracts::new(inputs, self, 0, kwargs.parallel && !context.parallel())?;
        Ok(contracts.float_series(|&[flag, s, k, t, r, sigma, q]| match self {
            Self::Black => discounted_black(flag, s, k, t, r, sigma),
            Self::BlackScholes => black_scholes(flag, s, k, t, r, sigma),
            Self::BlackScholesMerton => black_scholes_merton(flag, s, k, t, r, sigma, q),
        }))
    }
}

/// The undiscounted Black price of a call (`q` = 1) or a put (`q` = -1) on the forward `f`.
fn black(f: f64, k: f64, sigma: f64, t: f64, q: f64) -> f64 {
    let intrinsic = np_maximum(if q < 0.0 { k - f } else { f - k }, 0.0).abs();
    // Map in-the-money to out-of-the-money
    if q * (f - k) > 0.0 {
        return intrinsic + black(f, k, sigma, t, -q);
    }
    np_maximum(
        intrinsic,
        (f.sqrt() * k.sqrt()) * normalised_black((f / k).ln(), sigma * t.sqrt(), q),
    )
}

pub fn discounted_black(flag: f64, f: f64, k: f64, t: f64, r: f64, sigma: f64) -> f64 {
    let deflater = (-r * t).exp();
    black(f, k, sigma, t, flag) * deflater
}

pub fn black_scholes(flag: f64, s: f64, k: f64, t: f64, r: f64, sigma: f64) -> f64 {
    let deflater = (-r * t).exp();
    let f = s / deflater;
    black(f, k, sigma, t, flag) * deflater
}

pub fn black_scholes_merton(flag: f64, s: f64, k: f64, t: f64, r: f64, sigma: f64, q: f64) -> f64 {
    let f = s * ((r - q) * t).exp();
    let deflater = (-r * t).exp();
    black(f, k, sigma, t, flag) * deflater
}

#[polars_expr(output_type=Float64)]
fn pl_black(inputs: &[Series], context: CallerContext, kwargs: ParallelKwargs) -> PolarsResult<Series> {
    PricingModel::Black.prices(inputs, context, kwargs)
}

#[polars_expr(output_type=Float64)]
fn pl_black_scholes(inputs: &[Series], context: CallerContext, kwargs: ParallelKwargs) -> PolarsResult<Series> {
    PricingModel::BlackScholes.prices(inputs, context, kwargs)
}

#[polars_expr(output_type=Float64)]
fn pl_black_scholes_merton(inputs: &[Series], context: CallerContext, kwargs: ParallelKwargs) -> PolarsResult<Series> {
    PricingModel::BlackScholesMerton.prices(inputs, context, kwargs)
}
