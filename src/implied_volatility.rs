//! Implied volatility, a port of `py_vollib_vectorized.implied_volatility`, and its expression.

use polars::prelude::*;
use pyo3_polars::derive::{polars_expr, CallerContext};

use crate::lets_be_rational::solver::implied_volatility_from_a_transformed_rational_guess;
use crate::models::PricingModel;
use crate::numba_semantics::np_maximum;
use crate::utils::{Contracts, ModelKwargs, Row};

/// The volatility at which the model gives the discounted price of the contract `row`. It is NaN
/// when no volatility does: for a price below the intrinsic value or at or above the maximum price
/// of the contract.
fn implied_volatility(model: PricingModel, row: &Row) -> f64 {
    let [price, s, k, t, r, flag, q] = *row;
    let deflater = (-r * t).exp();
    let undiscounted_option_price = price / deflater;
    let f = match model {
        PricingModel::Black => s,
        PricingModel::BlackScholes => s / deflater,
        PricingModel::BlackScholesMerton => s * ((r - q) * t).exp(),
    };
    let intrinsic = np_maximum(if flag < 0.0 { k - f } else { f - k }, 0.0).abs();
    let maximum_price = if flag < 0.0 { k } else { f };
    if undiscounted_option_price < intrinsic || undiscounted_option_price >= maximum_price {
        return f64::NAN;
    }
    let sigma = implied_volatility_from_a_transformed_rational_guess(undiscounted_option_price, f, k, t, flag);
    if sigma == f64::MAX || sigma == -f64::MAX {
        return f64::NAN;
    }
    sigma
}

#[polars_expr(output_type=Float64)]
fn pl_implied_volatility(inputs: &[Series], context: CallerContext, kwargs: ModelKwargs) -> PolarsResult<Series> {
    let model = kwargs.model;
    let contracts = Contracts::new(inputs, model, 5, kwargs.parallel && !context.parallel())?;
    Ok(contracts.float_series(|row| implied_volatility(model, row)))
}
