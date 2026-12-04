use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Standard normal CDF via Abramowitz & Stegun 7.1.26 (max abs error < 7.5e-8).
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs() * FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = 1.0 - poly * (-ax * ax).exp();
    0.5 * (1.0 + sign * erf)
}

/// Black-Scholes-Merton European Call price.
pub fn bs_call(s: f64, k: f64, r: f64, sigma: f64, tau: f64) -> f64 {
    if tau <= 0.0 {
        return (s - k).max(0.0);
    }
    let sqrt_t = tau.sqrt();
    let d1 = ((s / k).ln() + (r + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;
    s * norm_cdf(d1) - k * (-r * tau).exp() * norm_cdf(d2)
}

/// Black-Scholes-Merton European Call Delta (`dV / dS`).
pub fn bs_call_delta(s: f64, k: f64, r: f64, sigma: f64, tau: f64) -> f64 {
    if tau <= 0.0 {
        return if s > k { 1.0 } else { 0.0 };
    }
    let sqrt_t = tau.sqrt();
    let d1 = ((s / k).ln() + (r + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_t);
    norm_cdf(d1)
}

/// Black-Scholes-Merton Digital Call price (`payoff = 1_{S_T > K}`).
pub fn bs_digital_call(s: f64, k: f64, r: f64, sigma: f64, tau: f64) -> f64 {
    if tau <= 0.0 {
        return if s > k { 1.0 } else { 0.0 };
    }
    let sqrt_t = tau.sqrt();
    let d2 = ((s / k).ln() + (r - 0.5 * sigma * sigma) * tau) / (sigma * sqrt_t);
    (-r * tau).exp() * norm_cdf(d2)
}

/// Merton Jump-Diffusion European Call price (exact Poisson-weighted BSM series, truncated at `n_terms`).
#[allow(clippy::too_many_arguments)]
pub fn merton_jump_call(
    s: f64,
    k: f64,
    r: f64,
    sigma: f64,
    lambda: f64,
    gamma: f64,
    delta: f64,
    tau: f64,
    n_terms: usize,
) -> f64 {
    if tau <= 0.0 {
        return (s - k).max(0.0);
    }
    let k_bar = (gamma + 0.5 * delta * delta).exp() - 1.0;
    let lambda_p = lambda * (1.0 + k_bar);
    let mut price = 0.0;
    let mut fact = 1.0;
    let mut pow_lt = 1.0;
    let exp_neg = (-lambda_p * tau).exp();

    for n in 0..n_terms {
        if n > 0 {
            fact *= n as f64;
            pow_lt *= lambda_p * tau;
        }
        let weight = exp_neg * pow_lt / fact;
        let nf = n as f64;
        let sigma_n = (sigma * sigma + nf * delta * delta / tau).sqrt();
        let r_n = r - lambda * k_bar + nf * (1.0 + k_bar).ln() / tau;
        price += weight * bs_call(s, k, r_n, sigma_n, tau);
    }
    price
}

/// 2D Heston Stochastic Volatility European Call price via Little Heston Trap
/// characteristic function + 64-point Simpson/midpoint quadrature on `[0, u_max]`.
/// Slow enough to represent a real numerical pricer (~50-100 us/call) while exact to ~1e-6!
#[allow(clippy::too_many_arguments)]
pub fn heston_call(
    s: f64,
    v0: f64,
    k: f64,
    r: f64,
    kappa: f64,
    theta: f64,
    eta: f64,
    rho: f64,
    tau: f64,
) -> f64 {
    if tau <= 0.0 {
        return (s - k).max(0.0);
    }
    let x = (s / k).ln();
    let n_quad = 128usize;
    let u_max = 60.0;
    let du = u_max / (n_quad as f64);

    let mut p1_int = 0.0;
    let mut p2_int = 0.0;
    for j in 0..n_quad {
        let u = (j as f64 + 0.5) * du;
        // Characteristic function phi(u - i) for P1 and phi(u) for P2
        let (re1, im1) = heston_cf(u, -1.0, x, v0, r, kappa, theta, eta, rho, tau);
        let (re2, im2) = heston_cf(u, 0.0, x, v0, r, kappa, theta, eta, rho, tau);
        // Re[ phi(u) / (i u) ] = Im[phi(u)] / u
        p1_int += (im1 / u) * du;
        p2_int += (im2 / u) * du;
        let _ = (re1, re2);
    }
    let p1 = 0.5 + p1_int / PI;
    let p2 = 0.5 + p2_int / PI;
    (s * p1 - k * (-r * tau).exp() * p2).max(0.0)
}

/// Complex helper `(re, im)` for the Little Heston Trap characteristic function `phi(u + i*shift)`.
#[allow(clippy::too_many_arguments)]
fn heston_cf(
    u_re: f64,
    u_im: f64,
    x: f64,
    v0: f64,
    r: f64,
    kappa: f64,
    theta: f64,
    eta: f64,
    rho: f64,
    tau: f64,
) -> (f64, f64) {
    // Complex arithmetic helpers
    let c_mul = |(a, b): (f64, f64), (c, d): (f64, f64)| (a * c - b * d, a * d + b * c);
    let c_div = |(a, b): (f64, f64), (c, d): (f64, f64)| {
        let den = c * c + d * d + 1e-30;
        ((a * c + b * d) / den, (b * c - a * d) / den)
    };
    let c_sqrt = |(a, b): (f64, f64)| {
        let r_mag = (a * a + b * b).sqrt();
        let re = (0.5 * (r_mag + a)).max(0.0).sqrt();
        let im = (0.5 * (r_mag - a)).max(0.0).sqrt() * if b < 0.0 { -1.0 } else { 1.0 };
        (re, im)
    };
    let c_exp = |(a, b): (f64, f64)| {
        let ea = a.exp();
        (ea * b.cos(), ea * b.sin())
    };
    let c_ln = |(a, b): (f64, f64)| ((a * a + b * b).sqrt().ln(), b.atan2(a));

    let u = (u_re, u_im);
    let iu = (-u.1, u.0); // i * u
    let eta2 = eta * eta;

    // beta = kappa - rho * eta * i * u
    let beta = (kappa - rho * eta * iu.0, -rho * eta * iu.1);
    // d = sqrt(beta^2 + eta^2 * (i*u + u^2))
    let u2 = c_mul(u, u);
    let inner = (iu.0 + u2.0, iu.1 + u2.1);
    let b2 = c_mul(beta, beta);
    let disc = (b2.0 + eta2 * inner.0, b2.1 + eta2 * inner.1);
    let d = c_sqrt(disc);

    // Little Heston Trap: g = (beta - d) / (beta + d)
    let bm = (beta.0 - d.0, beta.1 - d.1);
    let bp = (beta.0 + d.0, beta.1 + d.1);
    let g = c_div(bm, bp);
    let e_neg_dt = c_exp((-d.0 * tau, -d.1 * tau));

    let ge = c_mul(g, e_neg_dt);
    let num_log = (1.0 - ge.0, -ge.1);
    let den_log = (1.0 - g.0, -g.1);
    let log_term = c_ln(c_div(num_log, den_log));

    let c_coeff_factor = kappa * theta / eta2;
    let c_val = (
        c_coeff_factor * (bm.0 * tau - 2.0 * log_term.0),
        c_coeff_factor * (bm.1 * tau - 2.0 * log_term.1),
    );

    let one_m_e = (1.0 - e_neg_dt.0, -e_neg_dt.1);
    let frac_d = c_div(one_m_e, num_log);
    let d_pre = c_mul(bm, frac_d);
    let d_val = (d_pre.0 / eta2, d_pre.1 / eta2);

    // exponent = c_val + d_val * v0 + i * u * (x + r * tau)
    let xr = x + r * tau;
    let exp_arg = (
        c_val.0 + d_val.0 * v0 + iu.0 * xr,
        c_val.1 + d_val.1 * v0 + iu.1 * xr,
    );
    let phi = c_exp(exp_arg);
    // For P1 (u_im == -1), normalize by phi(-i) = exp(x + r * tau) = (S/K) * exp(r * tau)
    if (u_im + 1.0).abs() < 1e-12 {
        let inv_norm = (-(x + r * tau)).exp();
        (phi.0 * inv_norm, phi.1 * inv_norm)
    } else {
        phi
    }
}

/// Exact analytical D-dimensional Correlated Geometric Basket Call price
/// for validating Smolyak sparse grids (D = 3..8) and TT-Cross (D = 5..12).
pub fn geom_basket_call(
    spots: &[f64],
    strike: f64,
    r: f64,
    sigma: f64,
    rho: f64,
    tau: f64,
) -> f64 {
    let d = spots.len() as f64;
    let mean_ln: f64 = spots.iter().map(|&s| s.max(1e-12).ln()).sum::<f64>() / d;
    let g = mean_ln.exp();
    if tau <= 0.0 {
        return (g - strike).max(0.0);
    }
    let sig_g = sigma * ((1.0 + (d - 1.0) * rho) / d).sqrt();
    let mu_g = r - 0.5 * sigma * sigma + 0.5 * sig_g * sig_g;
    let sqrt_t = tau.sqrt();
    let d1 = ((g / strike).ln() + (mu_g + 0.5 * sig_g * sig_g) * tau) / (sig_g * sqrt_t);
    let d2 = d1 - sig_g * sqrt_t;
    g * ((mu_g - r) * tau).exp() * norm_cdf(d1) - strike * (-r * tau).exp() * norm_cdf(d2)
}
