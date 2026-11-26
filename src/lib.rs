//! The compiled half of `py_vollib_vectorized.polars`: Polars expressions that price option
//! contracts and compute their implied volatilities and greeks.
//!
//! The numerical kernels are a port of the numba kernels behind the pandas API of the package and
//! return the same numbers. The expressions are registered from Python with
//! `polars.plugins.register_plugin_function`.

mod greeks;
mod implied_volatility;
mod lets_be_rational;
mod models;
mod numba_semantics;
mod utils;

use pyo3::prelude::*;
use pyo3_polars::PolarsAllocator;

#[global_allocator]
static ALLOC: PolarsAllocator = PolarsAllocator::new();

#[pymodule]
fn _internal(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
