//! Rust port of the Let's Be Rational kernels that `py_vollib_vectorized` runs under numba.
//!
//! The kernels come from `py_lets_be_rational` 1.0.1 (© 2017 Gammon Capital LLC, MIT license, see
//! `py_vollib_vectorized/_lets_be_rational/LICENSE`), a Python implementation of Peter Jäckel's
//! LetsBeRational, whose source code resides at www.jaeckel.org/LetsBeRational.7z .
//!
//! ======================================================================================
//! Copyright © 2013-2014 Peter Jäckel.
//!
//! Permission to use, copy, modify, and distribute this software is freely granted,
//! provided that this notice is preserved.
//!
//! WARRANTY DISCLAIMER
//! The Software is provided "as is" without warranty of any kind, either express or implied,
//! including without limitation any implied warranties of condition, uninterrupted use,
//! merchantability, fitness for a particular purpose, or non-infringement.
//! ======================================================================================
//!
//! The port keeps the order of the floating point operations, the literals and the branch
//! structure of the Python source, so that both implementations return the same numbers.
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::manual_range_contains,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::nonminimal_bool,
    clippy::too_many_arguments
)]

pub mod black;
pub mod constants;
mod erf_cody;
mod normaldistribution;
mod rationalcubic;
pub mod solver;
