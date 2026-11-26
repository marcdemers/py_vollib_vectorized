//! Comparisons with the NaN behaviour of the numba kernels that this crate is a port of.
//!
//! The Rust kernels must return what `py_vollib_vectorized`'s numba kernels return, also when an
//! input is NaN, so they cannot use `f64::max` and `f64::min`, which ignore a NaN argument.

/// Python's `max(a, b)` as numba compiles it: `b` when `b > a`, otherwise `a`.
#[inline]
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python's `min(a, b)` as numba compiles it: `b` when `b < a`, otherwise `a`.
#[inline]
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `numpy.maximum(a, b)`: NaN when either argument is NaN.
#[inline]
pub fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}
