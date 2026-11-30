//! Port of the implied volatility solver of `py_vollib_vectorized._iv_models`, itself the solver of
//! `py_lets_be_rational.lets_be_rational` vectorized with numba, and of the functions it calls.

use super::black::{normalised_black_call, normalised_intrinsic, normalised_vega, square};
use super::constants::{
    DBL_EPSILON, DBL_MAX, DBL_MIN, DENORMALIZATION_CUTOFF, PI_OVER_SIX, SQRT_DBL_MAX, SQRT_ONE_OVER_THREE,
    SQRT_PI_OVER_TWO, SQRT_THREE, TWO_PI, TWO_PI_OVER_SQRT_TWENTY_SEVEN,
};
use super::normaldistribution::{inverse_norm_cdf, norm_cdf, norm_pdf};
use super::rationalcubic::{
    convex_rational_cubic_control_parameter_to_fit_second_derivative_at_left_side,
    convex_rational_cubic_control_parameter_to_fit_second_derivative_at_right_side, rational_cubic_interpolation,
};
use crate::numba_semantics::py_max;

const IMPLIED_VOLATILITY_MAXIMUM_ITERATIONS: u32 = 2;

fn householder_factor(newton: f64, halley: f64, hh3: f64) -> f64 {
    (1.0 + 0.5 * halley * newton) / (1.0 + newton * (halley + hh3 * newton / 6.0))
}

/// This weeds out denormalized (a.k.a. 'subnormal') numbers.
fn is_below_horizon(x: f64) -> bool {
    x.abs() < DENORMALIZATION_CUTOFF
}

fn compute_f_lower_map_and_first_two_derivatives(x: f64, s: f64) -> (f64, f64, f64) {
    let ax = x.abs();
    let z = SQRT_ONE_OVER_THREE * ax / s;
    let y = z * z;
    let s2 = s * s;
    let cdf = norm_cdf(-z);
    let pdf = norm_pdf(z);
    let fpp = PI_OVER_SIX * y / (s2 * s)
        * cdf
        * (8.0 * SQRT_THREE * s * ax + (3.0 * s2 * (s2 - 8.0) - 8.0 * x * x) * cdf / pdf)
        * (2.0 * y + 0.25 * s2).exp();
    let (f, fp) = if is_below_horizon(s) {
        (0.0, 1.0)
    } else {
        let cdf2 = cdf * cdf;
        let fp = TWO_PI * y * cdf2 * (y + 0.125 * s * s).exp();
        let f = if is_below_horizon(x) {
            0.0
        } else {
            TWO_PI_OVER_SQRT_TWENTY_SEVEN * ax * (cdf2 * cdf)
        };
        (f, fp)
    };
    (f, fp, fpp)
}

fn compute_f_upper_map_and_first_two_derivatives(x: f64, s: f64) -> (f64, f64, f64) {
    let f = norm_cdf(-0.5 * s);
    let (fp, fpp) = if is_below_horizon(x) {
        (-0.5, 0.0)
    } else {
        let w = square(x / s);
        (
            -0.5 * (0.5 * w).exp(),
            SQRT_PI_OVER_TWO * (w + 0.125 * s * s).exp() * w / s,
        )
    };
    (f, fp, fpp)
}

fn inverse_f_lower_map(x: f64, f: f64) -> f64 {
    if is_below_horizon(f) {
        0.0
    } else {
        (x / (SQRT_THREE * inverse_norm_cdf((f / (TWO_PI_OVER_SQRT_TWENTY_SEVEN * x.abs())).powf(1.0 / 3.0)))).abs()
    }
}

fn inverse_f_upper_map(f: f64) -> f64 {
    -2.0 * inverse_norm_cdf(f)
}

/// The implied Black volatility of an undiscounted option price, or NaN when the forward, the strike
/// or the time to expiration is not positive or the price is NaN.
pub fn implied_volatility_from_a_transformed_rational_guess(
    price: f64,
    forward: f64,
    strike: f64,
    time: f64,
    q: f64,
) -> f64 {
    if !(forward > 0.0 && strike > 0.0 && time > 0.0) || price.is_nan() {
        return f64::NAN;
    }
    let intrinsic = py_max(if q < 0.0 { strike - forward } else { forward - strike }, 0.0).abs();
    let x = (forward / strike).ln();
    // Map in-the-money to out-of-the-money
    let (price, q) = if q * x > 0.0 {
        (py_max(price - intrinsic, 0.0).abs(), -q)
    } else {
        (price, q)
    };
    unchecked_normalised_implied_volatility_from_a_transformed_rational_guess_with_limited_iterations(
        price / (forward.sqrt() * strike.sqrt()),
        x,
        q,
        IMPLIED_VOLATILITY_MAXIMUM_ITERATIONS,
    ) / time.sqrt()
}

/// See http://en.wikipedia.org/wiki/Householder%27s_method for a detailed explanation of the third order Householder iteration.
///
/// Given the objective function g(s) whose root x such that 0 = g(s) we seek, iterate
///
///     s_n+1  =  s_n  -  (g/g') · [ 1 - (g''/g')·(g/g') ] / [ 1 - (g/g')·( (g''/g') - (g'''/g')·(g/g')/6 ) ]
///
/// Denoting  newton:=-(g/g'), halley:=(g''/g'), and hh3:=(g'''/g'), this reads
///
///     s_n+1  =  s_n  +  newton · [ 1 + halley·newton/2 ] / [ 1 + newton·( halley + hh3·newton/6 ) ]
///
/// NOTE that this function returns 0 when beta<intrinsic without any safety checks.
///
/// As in the Python source, the rational cubic of the upper segment is fitted whenever the second
/// derivative of the upper map is above `-SQRT_DBL_MAX`. The C++ original also wants it below
/// `SQRT_DBL_MAX`: that bound would change the results for |x| of 487 and more, and stays left out.
fn unchecked_normalised_implied_volatility_from_a_transformed_rational_guess_with_limited_iterations(
    beta: f64,
    x: f64,
    q: f64,
    n: u32,
) -> f64 {
    let (mut beta, mut x, mut q) = (beta, x, q);
    // Subtract intrinsic.
    if q * x > 0.0 {
        beta = py_max(beta - normalised_intrinsic(x, q), 0.0).abs();
        q = -q;
    }
    // Map puts to calls
    if q < 0.0 {
        x = -x;
    }
    // For negative or zero prices we return 0.
    if beta <= 0.0 {
        return 0.0;
    }
    // For positive but denormalized (a.k.a. 'subnormal') prices, we return 0 since it would be impossible to
    // converge to full machine accuracy anyway.
    if beta < DENORMALIZATION_CUTOFF {
        return 0.0;
    }
    let b_max = (0.5 * x).exp();
    let mut iterations = 0;
    let mut direction_reversal_count = 0;
    let mut s;
    let mut ds = -DBL_MAX;
    let mut ds_previous = 0.0;
    let mut s_left = DBL_MIN;
    let mut s_right = DBL_MAX;
    // The temptation is great to use the optimised form b_c = exp(x/2)/2-exp(-x/2)·Phi(sqrt(-2·x)) but that would
    // require implementing all of the above types of round-off and over/underflow handling for this expression, too.
    let s_c = (2.0 * x).abs().sqrt();
    let b_c = normalised_black_call(x, s_c);
    let v_c = normalised_vega(x, s_c);
    // Four branches.
    if beta < b_c {
        let s_l = s_c - b_c / v_c;
        let b_l = normalised_black_call(x, s_l);
        if beta < b_l {
            let (f_lower_map_l, d_f_lower_map_l_d_beta, d2_f_lower_map_l_d_beta2) =
                compute_f_lower_map_and_first_two_derivatives(x, s_l);
            let r_ll = convex_rational_cubic_control_parameter_to_fit_second_derivative_at_right_side(
                0.0,
                b_l,
                0.0,
                f_lower_map_l,
                1.0,
                d_f_lower_map_l_d_beta,
                d2_f_lower_map_l_d_beta2,
                true,
            );
            let mut f =
                rational_cubic_interpolation(beta, 0.0, b_l, 0.0, f_lower_map_l, 1.0, d_f_lower_map_l_d_beta, r_ll);
            // This can happen due to roundoff truncation for extreme values such as |x|>500.
            if !(f > 0.0) {
                // We switch to quadratic interpolation using f(0)≡0, f(b_l), and f'(0)≡1 to specify the quadratic.
                let t = beta / b_l;
                f = (f_lower_map_l * t + b_l * (1.0 - t)) * t;
            }
            s = inverse_f_lower_map(x, f);
            s_right = s_l;
            //
            // In this branch, which comprises the lowest segment, the objective function is
            //     g(s) = 1/ln(b(x,s)) - 1/ln(beta)
            //          ≡ 1/ln(b(s)) - 1/ln(beta)
            // This makes
            //              g'               =   -b'/(b·ln(b)²)
            //              newton = -g/g'   =   (ln(beta)-ln(b))·ln(b)/ln(beta)·b/b'
            //              halley = g''/g'  =   b''/b'  -  b'/b·(1+2/ln(b))
            //              hh3    = g'''/g' =   b'''/b' +  2(b'/b)²·(1+3/ln(b)·(1+1/ln(b)))  -  3(b''/b)·(1+2/ln(b))
            //
            // The Householder(3) iteration is
            //     s_n+1  =  s_n  +  newton · [ 1 + halley·newton/2 ] / [ 1 + newton·( halley + hh3·newton/6 ) ]
            //
            while iterations < n && ds.abs() > DBL_EPSILON * s {
                if ds * ds_previous < 0.0 {
                    direction_reversal_count += 1;
                }
                if iterations > 0 && (3 == direction_reversal_count || !(s > s_left && s < s_right)) {
                    // If looping inefficently, or the forecast step takes us outside the bracket, or onto its
                    // edges, switch to binary nesting.
                    // NOTE that this can only really happen for very extreme values of |x|, such as |x| = |ln(F/K)| > 500.
                    s = 0.5 * (s_left + s_right);
                    if s_right - s_left <= DBL_EPSILON * s {
                        break;
                    }
                    direction_reversal_count = 0;
                    ds = 0.0;
                }
                ds_previous = ds;
                let b = normalised_black_call(x, s);
                let bp = normalised_vega(x, s);
                if b > beta && s < s_right {
                    s_right = s;
                } else if b < beta && s > s_left {
                    // Tighten the bracket if applicable.
                    s_left = s;
                }
                if b <= 0.0 || bp <= 0.0 {
                    // Numerical underflow. Switch to binary nesting for this iteration.
                    ds = 0.5 * (s_left + s_right) - s;
                } else {
                    let ln_b = b.ln();
                    let ln_beta = beta.ln();
                    let bpob = bp / b;
                    let h = x / s;
                    let b_halley = h * h / s - s / 4.0;
                    let newton = (ln_beta - ln_b) * ln_b / ln_beta / bpob;
                    let halley = b_halley - bpob * (1.0 + 2.0 / ln_b);
                    let b_hh3 = b_halley * b_halley - 3.0 * square(h / s) - 0.25;
                    let hh3 = b_hh3 + 2.0 * square(bpob) * (1.0 + 3.0 / ln_b * (1.0 + 1.0 / ln_b))
                        - 3.0 * b_halley * bpob * (1.0 + 2.0 / ln_b);
                    ds = newton * householder_factor(newton, halley, hh3);
                }
                ds = py_max(-0.5 * s, ds);
                s += ds;
                iterations += 1;
            }
            return s;
        } else {
            let v_l = normalised_vega(x, s_l);
            let r_lm = convex_rational_cubic_control_parameter_to_fit_second_derivative_at_right_side(
                b_l,
                b_c,
                s_l,
                s_c,
                1.0 / v_l,
                1.0 / v_c,
                0.0,
                false,
            );
            s = rational_cubic_interpolation(beta, b_l, b_c, s_l, s_c, 1.0 / v_l, 1.0 / v_c, r_lm);
            s_left = s_l;
            s_right = s_c;
        }
    } else {
        let s_h = if v_c > DBL_MIN { s_c + (b_max - b_c) / v_c } else { s_c };
        let b_h = normalised_black_call(x, s_h);
        if beta <= b_h {
            let v_h = normalised_vega(x, s_h);
            let r_hm = convex_rational_cubic_control_parameter_to_fit_second_derivative_at_left_side(
                b_c,
                b_h,
                s_c,
                s_h,
                1.0 / v_c,
                1.0 / v_h,
                0.0,
                false,
            );
            s = rational_cubic_interpolation(beta, b_c, b_h, s_c, s_h, 1.0 / v_c, 1.0 / v_h, r_hm);
            s_left = s_c;
            s_right = s_h;
        } else {
            let (f_upper_map_h, d_f_upper_map_h_d_beta, d2_f_upper_map_h_d_beta2) =
                compute_f_upper_map_and_first_two_derivatives(x, s_h);
            let mut f = -DBL_MAX;
            if d2_f_upper_map_h_d_beta2 > -SQRT_DBL_MAX {
                let r_hh = convex_rational_cubic_control_parameter_to_fit_second_derivative_at_left_side(
                    b_h,
                    b_max,
                    f_upper_map_h,
                    0.0,
                    d_f_upper_map_h_d_beta,
                    -0.5,
                    d2_f_upper_map_h_d_beta2,
                    true,
                );
                f = rational_cubic_interpolation(
                    beta,
                    b_h,
                    b_max,
                    f_upper_map_h,
                    0.0,
                    d_f_upper_map_h_d_beta,
                    -0.5,
                    r_hh,
                );
            }
            if f <= 0.0 {
                let h = b_max - b_h;
                let t = (beta - b_h) / h;
                // We switch to quadratic interpolation using f(b_h), f(b_max)≡0, and f'(b_max)≡-1/2 to specify
                // the quadratic.
                f = (f_upper_map_h * (1.0 - t) + 0.5 * h * t) * (1.0 - t);
            }
            s = inverse_f_upper_map(f);
            s_left = s_h;
            // Else we better drop through and let the objective function be g(s) = b(x,s)-beta.
            if beta > 0.5 * b_max {
                //
                // In this branch, which comprises the upper segment, the objective function is
                //     g(s) = ln(b_max-beta)-ln(b_max-b(x,s))
                //          ≡ ln((b_max-beta)/(b_max-b(s)))
                // This makes
                //              g'               =   b'/(b_max-b)
                //              newton = -g/g'   =   ln((b_max-b)/(b_max-beta))·(b_max-b)/b'
                //              halley = g''/g'  =   b''/b'  +  b'/(b_max-b)
                //              hh3    = g'''/g' =   b'''/b' +  g'·(2g'+3b''/b')
                // and the iteration is
                //     s_n+1  =  s_n  +  newton · [ 1 + halley·newton/2 ] / [ 1 + newton·( halley + hh3·newton/6 ) ].
                //
                while iterations < n && ds.abs() > DBL_EPSILON * s {
                    if ds * ds_previous < 0.0 {
                        direction_reversal_count += 1;
                    }
                    if iterations > 0 && (3 == direction_reversal_count || !(s > s_left && s < s_right)) {
                        // If looping inefficently, or the forecast step takes us outside the bracket, or
                        // onto its edges, switch to binary nesting.
                        // NOTE that this can only really happen for very extreme values of |x|, such as |x| = |ln(F/K)| > 500.
                        s = 0.5 * (s_left + s_right);
                        if s_right - s_left <= DBL_EPSILON * s {
                            break;
                        }
                        direction_reversal_count = 0;
                        ds = 0.0;
                    }
                    ds_previous = ds;
                    let b = normalised_black_call(x, s);
                    let bp = normalised_vega(x, s);
                    if b > beta && s < s_right {
                        s_right = s;
                    } else if b < beta && s > s_left {
                        // Tighten the bracket if applicable.
                        s_left = s;
                    }
                    if b >= b_max || bp <= DBL_MIN {
                        // Numerical underflow. Switch to binary nesting for this iteration.
                        ds = 0.5 * (s_left + s_right) - s;
                    } else {
                        let b_max_minus_b = b_max - b;
                        let g = ((b_max - beta) / b_max_minus_b).ln();
                        let gp = bp / b_max_minus_b;
                        let b_halley = square(x / s) / s - s / 4.0;
                        let b_hh3 = b_halley * b_halley - 3.0 * square(x / (s * s)) - 0.25;
                        let newton = -g / gp;
                        let halley = b_halley + gp;
                        let hh3 = b_hh3 + gp * (2.0 * gp + 3.0 * b_halley);
                        ds = newton * householder_factor(newton, halley, hh3);
                    }
                    ds = py_max(-0.5 * s, ds);
                    s += ds;
                    iterations += 1;
                }
                return s;
            }
        }
    }
    // In this branch, which comprises the two middle segments, the objective function is g(s) = b(x,s)-beta, or
    // g(s) = b(s) - beta, for short.
    // This makes
    //              newton = -g/g'   =  -(b-beta)/b'
    //              halley = g''/g'  =    b''/b'    =  x²/s³-s/4
    //              hh3    = g'''/g' =    b'''/b'   =  halley² - 3·(x/s²)² - 1/4
    // and the iteration is
    //     s_n+1  =  s_n  +  newton · [ 1 + halley·newton/2 ] / [ 1 + newton·( halley + hh3·newton/6 ) ].
    //
    while iterations < n && ds.abs() > DBL_EPSILON * s {
        if ds * ds_previous < 0.0 {
            direction_reversal_count += 1;
        }
        if iterations > 0 && (3 == direction_reversal_count || !(s > s_left && s < s_right)) {
            // If looping inefficently, or the forecast step takes us outside the bracket, or onto its edges,
            // switch to binary nesting.
            // NOTE that this can only really happen for very extreme values of |x|, such as |x| = |ln(F/K)| > 500.
            s = 0.5 * (s_left + s_right);
            if s_right - s_left <= DBL_EPSILON * s {
                break;
            }
            direction_reversal_count = 0;
            ds = 0.0;
        }
        ds_previous = ds;
        let b = normalised_black_call(x, s);
        let bp = normalised_vega(x, s);
        if b > beta && s < s_right {
            s_right = s;
        } else if b < beta && s > s_left {
            // Tighten the bracket if applicable.
            s_left = s;
        }
        let newton = (beta - b) / bp;
        let halley = square(x / s) / s - s / 4.0;
        let hh3 = halley * halley - 3.0 * square(x / (s * s)) - 0.25;
        ds = py_max(-0.5 * s, newton * householder_factor(newton, halley, hh3));
        s += ds;
        iterations += 1;
    }
    s
}
