use crate::chebyshev::XvaError;

/// Empirical counterparty credit exposure metrics matching arXiv:2507.09004 Appendix B.
#[derive(Debug, Clone, PartialEq)]
pub struct ExposureMetrics {
    pub ee: f64,
    pub pfe: f64,
    pub ces: f64,
    pub alpha: f64,
    pub n_paths: usize,
}

/// Compute empirical Expected Exposure (EE), Potential Future Exposure (PFE_alpha),
/// and Credit Expected Shortfall (CES_alpha) from raw derivative mark-to-market values `values`.
/// Floors each value at zero: `x_i = max(values[i], 0)`.
pub fn compute_exposure_metrics(values: &[f64], alpha: f64) -> Result<ExposureMetrics, XvaError> {
    if values.is_empty() {
        return Err(XvaError::InvalidInput("values must be non-empty".into()));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(XvaError::InvalidInput(format!(
            "alpha must be in (0, 1), got {alpha}"
        )));
    }
    let mut pos = Vec::with_capacity(values.len());
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(XvaError::NonFiniteValue(format!(
                "non-finite value at index {i}: {v}"
            )));
        }
        pos.push(v.max(0.0));
    }
    pos.sort_by(|a, b| a.total_cmp(b));

    let n = pos.len();
    let nf = n as f64;
    let ee = pos.iter().sum::<f64>() / nf;

    // Exact empirical quantile index from arXiv:2507.09004 Eq. (empirical_PFE):
    // 1-based index floor(n * alpha) + 1 -> 0-based index min(n - 1, floor(n * alpha))
    let idx = ((nf * alpha).floor() as usize).min(n - 1);
    let pfe = pos[idx];

    // Exact empirical CES formula from arXiv:2507.09004 Eq. (empirical_CES):
    // (1 / (n * (1 - alpha))) * (x^(idx) * (idx + 1 - n*alpha) + sum_{i = idx+1..n} x^(i))
    let frac = ((idx + 1) as f64) - nf * alpha;
    let tail_sum: f64 = frac * pos[idx] + pos[idx + 1..].iter().sum::<f64>();
    let ces = tail_sum / (nf * (1.0 - alpha));

    Ok(ExposureMetrics {
        ee,
        pfe,
        ces,
        alpha,
        n_paths: n,
    })
}

/// Compute collateralized netting-set exposure values:
/// `E_i = max(sum_k trade_values[k][i] - collateral_i, 0)` with CSA Variation Margin
/// threshold `vm_threshold >= 0` and minimum transfer amount `mta >= 0`.
pub fn netting_set_exposures(
    trade_values: &[Vec<f64>],
    vm_threshold: f64,
    mta: f64,
) -> Result<Vec<f64>, XvaError> {
    if trade_values.is_empty() {
        return Err(XvaError::InvalidInput("trade_values must be non-empty".into()));
    }
    if !vm_threshold.is_finite() || vm_threshold < 0.0 || !mta.is_finite() || mta < 0.0 {
        return Err(XvaError::InvalidInput(
            "vm_threshold and mta must be finite and >= 0".into(),
        ));
    }
    let n = trade_values[0].len();
    if n == 0 {
        return Err(XvaError::InvalidInput("path count must be > 0".into()));
    }
    for (k, t) in trade_values.iter().enumerate() {
        if t.len() != n {
            return Err(XvaError::InvalidInput(format!(
                "trade {k} has {} paths, expected {n}",
                t.len()
            )));
        }
    }
    let mut net = vec![0.0; n];
    for t in trade_values {
        for (i, &v) in t.iter().enumerate() {
            if !v.is_finite() {
                return Err(XvaError::NonFiniteValue(format!(
                    "non-finite trade value at path {i}: {v}"
                )));
            }
            net[i] += v;
        }
    }
    // Apply simplified bilateral VM collateral: if net > threshold + mta, collateral posted is (net - threshold).
    let trigger = vm_threshold + mta;
    for v in &mut net {
        let collateral = if *v > trigger { *v - vm_threshold } else { 0.0 };
        *v = (*v - collateral).max(0.0);
    }
    Ok(net)
}

/// Unilateral Credit Valuation Adjustment (CVA) over a discrete time grid:
/// `CVA = lgd * sum_u discount_factors[u] * pd_increments[u] * ee_profile[u]`.
pub fn compute_cva(
    ee_profile: &[f64],
    discount_factors: &[f64],
    pd_increments: &[f64],
    lgd: f64,
) -> Result<f64, XvaError> {
    if ee_profile.len() != discount_factors.len() || ee_profile.len() != pd_increments.len() {
        return Err(XvaError::InvalidInput(
            "ee_profile, discount_factors, and pd_increments must have equal length".into(),
        ));
    }
    if !lgd.is_finite() || !(0.0..=1.0).contains(&lgd) {
        return Err(XvaError::InvalidInput(format!(
            "lgd must be in [0, 1], got {lgd}"
        )));
    }
    let mut sum = 0.0;
    for i in 0..ee_profile.len() {
        let ee = ee_profile[i];
        let df = discount_factors[i];
        let dp = pd_increments[i];
        if !ee.is_finite() || !df.is_finite() || !dp.is_finite() || df < 0.0 || dp < 0.0 {
            return Err(XvaError::InvalidInput(format!(
                "invalid CVA grid entry at index {i}"
            )));
        }
        sum += df * dp * ee;
    }
    Ok(lgd * sum)
}

/// Compute empirical negative exposure metrics (ENE, negative PFE_alpha, negative CES_alpha)
/// from raw derivative mark-to-market values `values` via `x_i = max(-values[i], 0)`.
/// Used for Debit Valuation Adjustment (DVA) and Funding Benefit Adjustment (FBA).
pub fn compute_negative_exposure_metrics(
    values: &[f64],
    alpha: f64,
) -> Result<ExposureMetrics, XvaError> {
    let neg: Vec<f64> = values.iter().map(|&v| -v).collect();
    compute_exposure_metrics(&neg, alpha)
}

/// Funding Valuation Adjustment (FVA) breakdown: `fva = fca - fba`.
#[derive(Debug, Clone, PartialEq)]
pub struct FvaBreakdown {
    /// Funding Cost Adjustment (cost of funding positive uncollateralized exposure `EE`).
    pub fca: f64,
    /// Funding Benefit Adjustment (benefit from negative uncollateralized exposure `ENE`).
    pub fba: f64,
    /// Net Funding Valuation Adjustment (`fca - fba`).
    pub fva: f64,
}

/// Unilateral Debit Valuation Adjustment (DVA) over a discrete time grid:
/// `DVA = own_lgd * sum_u discount_factors[u] * own_pd_increments[u] * ene_profile[u]`.
pub fn compute_dva(
    ene_profile: &[f64],
    discount_factors: &[f64],
    own_pd_increments: &[f64],
    own_lgd: f64,
) -> Result<f64, XvaError> {
    compute_cva(ene_profile, discount_factors, own_pd_increments, own_lgd)
}

/// Funding Valuation Adjustment (FVA = FCA - FBA) over a discrete time grid:
/// - `FCA = sum_u discount_factors[u] * borrow_spreads[u] * ee_profile[u] * dt_steps[u]`
/// - `FBA = sum_u discount_factors[u] * lend_spreads[u] * ene_profile[u] * dt_steps[u]`
pub fn compute_fva(
    ee_profile: &[f64],
    ene_profile: &[f64],
    discount_factors: &[f64],
    dt_steps: &[f64],
    borrow_spreads: &[f64],
    lend_spreads: &[f64],
) -> Result<FvaBreakdown, XvaError> {
    let m = ee_profile.len();
    if ene_profile.len() != m
        || discount_factors.len() != m
        || dt_steps.len() != m
        || borrow_spreads.len() != m
        || lend_spreads.len() != m
    {
        return Err(XvaError::InvalidInput(
            "all FVA profile slices must have equal length".into(),
        ));
    }
    let mut fca = 0.0;
    let mut fba = 0.0;
    for i in 0..m {
        let ee = ee_profile[i];
        let ene = ene_profile[i];
        let df = discount_factors[i];
        let dt = dt_steps[i];
        let sb = borrow_spreads[i];
        let sl = lend_spreads[i];
        if !ee.is_finite()
            || !ene.is_finite()
            || !df.is_finite()
            || !dt.is_finite()
            || !sb.is_finite()
            || !sl.is_finite()
            || df < 0.0
            || dt < 0.0
            || sb < 0.0
            || sl < 0.0
        {
            return Err(XvaError::InvalidInput(format!(
                "invalid FVA entry at index {i}"
            )));
        }
        fca += df * sb * ee * dt;
        fba += df * sl * ene * dt;
    }
    Ok(FvaBreakdown {
        fca,
        fba,
        fva: fca - fba,
    })
}

/// Pathwise CVA Delta estimator (Section 4.3.1, Eq. 12 of arXiv:2507.09004):
/// `CVA'(s0) = lgd * sum_u df_u * dPD_u * (1/n) * sum_i V'_{t_u}(s_{t_u}^i) * (s_{t_u}^i / s0)`.
pub fn compute_cva_delta(
    spot_paths: &[Vec<f64>],
    delta_paths: &[Vec<f64>],
    s0: f64,
    discount_factors: &[f64],
    pd_increments: &[f64],
    lgd: f64,
) -> Result<f64, XvaError> {
    if !s0.is_finite() || s0 <= 0.0 {
        return Err(XvaError::InvalidInput("s0 must be finite and > 0".into()));
    }
    let m = spot_paths.len();
    if delta_paths.len() != m || discount_factors.len() != m || pd_increments.len() != m {
        return Err(XvaError::InvalidInput(
            "time-grid lengths must match across all inputs".into(),
        ));
    }
    let mut sum = 0.0;
    for u in 0..m {
        let n = spot_paths[u].len();
        if n == 0 || delta_paths[u].len() != n {
            return Err(XvaError::InvalidInput(format!(
                "mismatched or empty paths at time step {u}"
            )));
        }
        let mut path_sum = 0.0;
        for i in 0..n {
            path_sum += delta_paths[u][i] * (spot_paths[u][i] / s0);
        }
        let mean_sens = path_sum / (n as f64);
        sum += discount_factors[u] * pd_increments[u] * mean_sens;
    }
    Ok(lgd * sum)
}

/// Sensitivity-based ISDA-SIMM Initial Margin Valuation Adjustment (MVA)
/// (Section 4.3.2, Eq. 14-15 of arXiv:2507.09004):
/// Approximates inner MPOR P&L via `delta_t(z_t^i) * shock_j` for each outer path `i`,
/// computes the `alpha`-quantile `IM_t^i`, and integrates `E[IM_t] * funding_spread * dt`.
pub fn compute_isda_simm_mva(
    delta_paths: &[Vec<f64>],
    mpor_shocks: &[f64],
    dt_steps: &[f64],
    funding_spreads: &[f64],
    alpha: f64,
) -> Result<f64, XvaError> {
    if mpor_shocks.is_empty() {
        return Err(XvaError::InvalidInput("mpor_shocks must be non-empty".into()));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(XvaError::InvalidInput("alpha must be in (0, 1)".into()));
    }
    let m = delta_paths.len();
    if dt_steps.len() != m || funding_spreads.len() != m {
        return Err(XvaError::InvalidInput(
            "delta_paths, dt_steps, and funding_spreads must have equal length".into(),
        ));
    }
    // Pre-sort positive and negative shock quantiles:
    // For linear delta_i * shock_j, Q_alpha(delta_i * shock) =
    //   delta_i * Q_alpha(shock)        if delta_i >= 0
    //   delta_i * Q_{1 - alpha}(shock)  if delta_i < 0
    let mut sorted_shocks = mpor_shocks.to_vec();
    sorted_shocks.sort_by(|a, b| a.total_cmp(b));
    let p = sorted_shocks.len();
    let idx_hi = (((p as f64) * alpha).floor() as usize).min(p - 1);
    let idx_lo = (((p as f64) * (1.0 - alpha)).floor() as usize).min(p - 1);
    let q_hi = sorted_shocks[idx_hi];
    let q_lo = sorted_shocks[idx_lo];

    let mut mva = 0.0;
    for u in 0..m {
        let deltas = &delta_paths[u];
        if deltas.is_empty() {
            return Err(XvaError::InvalidInput(format!(
                "empty delta_paths at step {u}"
            )));
        }
        let mut im_sum = 0.0;
        for &d in deltas {
            let im = if d >= 0.0 { d * q_hi } else { d * q_lo };
            im_sum += im.max(0.0);
        }
        let mean_im = im_sum / (deltas.len() as f64);
        mva += funding_spreads[u] * dt_steps[u] * mean_im;
    }
    Ok(mva)
}
