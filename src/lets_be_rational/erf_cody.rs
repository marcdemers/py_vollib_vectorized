//! Port of `py_lets_be_rational.erf_cody`: W. J. Cody's rational Chebyshev approximations of
//! erfc(x) and exp(x*x)*erfc(x).
//!
//! The main computation evaluates near-minimax approximations from "Rational Chebyshev
//! approximations for the error function" by W. J. Cody, Math. Comp., 1969, PP. 631-638.

const A: [f64; 5] = [
    3.1611237438705656,
    113.864154151050156,
    377.485237685302021,
    3209.37758913846947,
    0.185777706184603153,
];
const B: [f64; 4] = [
    23.6012909523441209,
    244.024637934444173,
    1282.61652607737228,
    2844.23683343917062,
];
const C: [f64; 9] = [
    0.564188496988670089,
    8.88314979438837594,
    66.1191906371416295,
    298.635138197400131,
    881.95222124176909,
    1712.04761263407058,
    2051.07837782607147,
    1230.33935479799725,
    2.15311535474403846e-8,
];
const D: [f64; 8] = [
    15.7449261107098347,
    117.693950891312499,
    537.181101862009858,
    1621.38957456669019,
    3290.79923573345963,
    4362.61909014324716,
    3439.36767414372164,
    1230.33935480374942,
];
const P: [f64; 6] = [
    0.305326634961232344,
    0.360344899949804439,
    0.125781726111229246,
    0.0160837851487422766,
    6.58749161529837803e-4,
    0.0163153871373020978,
];
const Q: [f64; 5] = [
    2.56852019228982242,
    1.87295284992346047,
    0.527905102951428412,
    0.0605183413124413191,
    0.00233520497626869185,
];

const ZERO: f64 = 0.0;
const ONE: f64 = 1.0;
const TWO: f64 = 2.0;
const FOUR: f64 = 4.0;
const SQRPI: f64 = 0.56418958354775628695;
const THRESH: f64 = 0.46875;
const SIXTEEN: f64 = 16.0;

/// The numbers below were preselected for IEEE double precision.
///
/// * `XINF`: the largest positive finite floating-point number.
/// * `XNEG`: the largest negative argument acceptable to ERFCX.
/// * `XSMALL`: argument below which erf(x) may be represented by 2*x/sqrt(pi).
/// * `XBIG`: largest argument acceptable to ERFC.
/// * `XHUGE`: argument above which 1.0 - 1/(2*x*x) = 1.0 to machine precision.
/// * `XMAX`: largest acceptable argument to ERFCX.
const XINF: f64 = 1.79e308;
const XNEG: f64 = -26.628;
const XSMALL: f64 = 1.11e-16;
const XBIG: f64 = 26.543;
const XHUGE: f64 = 6.71e7;
const XMAX: f64 = 2.53e307;

/// The functions of the packet that this crate calls, the `JINT` values 1 and 2 of `CALERF`.
#[derive(Clone, Copy, PartialEq)]
enum ErrorFunction {
    Complementary,
    ScaledComplementary,
}

fn d_int(x: f64) -> f64 {
    if x > 0.0 {
        x.floor()
    } else {
        -(-x).floor()
    }
}

fn calerf(x: f64, function: ErrorFunction) -> f64 {
    let y = x.abs();
    let mut result;
    if y <= THRESH {
        let mut ysq = ZERO;
        if y > XSMALL {
            ysq = y * y;
        }
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        result = x * (xnum + A[3]) / (xden + B[3]);
        result = ONE - result;
        if function == ErrorFunction::ScaledComplementary {
            result *= ysq.exp();
        }
        return result;
    } else if y <= FOUR {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        result = (xnum + C[7]) / (xden + D[7]);
        if function != ErrorFunction::ScaledComplementary {
            let ysq = d_int(y * SIXTEEN) / SIXTEEN;
            let del = (y - ysq) * (y + ysq);
            result *= (-ysq * ysq).exp() * (-del).exp();
        }
    } else {
        result = ZERO;
        if y >= XBIG {
            if function != ErrorFunction::ScaledComplementary || y >= XMAX {
                return fix_up_for_negative_argument_erf_etc(function, result, x);
            }
            if y >= XHUGE {
                result = SQRPI / y;
                return fix_up_for_negative_argument_erf_etc(function, result, x);
            }
        }
        let ysq = ONE / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        result = ysq * (xnum + P[4]) / (xden + Q[4]);
        result = (SQRPI - result) / y;
        if function != ErrorFunction::ScaledComplementary {
            let ysq = d_int(y * SIXTEEN) / SIXTEEN;
            let del = (y - ysq) * (y + ysq);
            result *= (-ysq * ysq).exp() * (-del).exp();
        }
    }
    fix_up_for_negative_argument_erf_etc(function, result, x)
}

fn fix_up_for_negative_argument_erf_etc(function: ErrorFunction, result: f64, x: f64) -> f64 {
    if !(x < ZERO) {
        return result;
    }
    match function {
        ErrorFunction::Complementary => TWO - result,
        ErrorFunction::ScaledComplementary => {
            if x < XNEG {
                XINF
            } else {
                let ysq = d_int(x * SIXTEEN) / SIXTEEN;
                let del = (x - ysq) * (x + ysq);
                let y = (ysq * ysq).exp() * del.exp();
                y + y - result
            }
        },
    }
}

/// erfc(x).
pub fn erfc_cody(x: f64) -> f64 {
    calerf(x, ErrorFunction::Complementary)
}

/// exp(x*x) * erfc(x).
pub fn erfcx_cody(x: f64) -> f64 {
    calerf(x, ErrorFunction::ScaledComplementary)
}
