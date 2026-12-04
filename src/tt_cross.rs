use crate::chebyshev::{
    chebyshev_nodes, chebyshev_nodes_unit, clenshaw_eval_unit, dct1_chebyshev_coeffs, map_to_unit,
    XvaError,
};

/// Distribution-free a posteriori validation certificate for high-dimensional TT-Cross.
///
/// Given `k_val` independent held-out scenarios `z^1..z^{k_val} ~ Z_t`:
/// `P( P_{Z_t}( |V(Z_t) - U(Z_t)| > max_err ) <= delta ) >= 1 - (1 - delta)^{k_val}`.
#[derive(Debug, Clone)]
pub struct ValidationCertificate {
    pub k_val: usize,
    pub max_err: f64,
    pub mean_err: f64,
    pub delta: f64,
    pub confidence: f64,
    pub pricer_calls: usize,
    pub max_pivot_cond: f64,
}

/// Configuration for Tier-3 Oversampled Chebyshev TT-Cross.
#[derive(Debug, Clone)]
pub struct TTCrossConfig {
    /// Chebyshev degree per dimension (`n_1 = degree + 1` nodes per mode).
    pub degree: usize,
    /// Target maximum TT-rank `r`.
    pub max_rank: usize,
    /// Oversampling factor for `rect_maxvol` (`r_over = max_rank + oversample`).
    pub oversample: usize,
    /// Number of alternating left-right-left sweeps.
    pub sweeps: usize,
    /// SVD noise-floor truncation threshold (relative to largest singular value, or absolute floor).
    pub noise_floor: f64,
    /// Deterministic PRNG seed for auxiliary anchor fibers.
    pub seed: u64,
}

impl Default for TTCrossConfig {
    fn default() -> Self {
        Self {
            degree: 8,
            max_rank: 6,
            oversample: 3,
            sweeps: 4,
            noise_floor: 1e-5,
            seed: 42,
        }
    }
}

/// A single TT-core of shape `(r_left, n_mode, r_right)` stored in row-major order,
/// transformed along the mode axis into Chebyshev coefficients so evaluation uses Clenshaw!
#[derive(Debug, Clone)]
pub struct TTCore {
    pub r_left: usize,
    pub n_mode: usize,
    pub r_right: usize,
    /// Row-major Chebyshev coefficients: `data[(a * n_mode + k) * r_right + b]`.
    pub cheb_coeffs: Vec<f64>,
}

impl TTCore {
    /// Contract this core at unit coordinate `z in [-1, 1]` using Clenshaw's algorithm,
    /// returning an `r_left x r_right` matrix in row-major order.
    pub fn eval_matrix(&self, z: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.r_left * self.r_right];
        let mut fiber = vec![0.0; self.n_mode];
        for a in 0..self.r_left {
            for b in 0..self.r_right {
                for (k, slot) in fiber.iter_mut().enumerate().take(self.n_mode) {
                    *slot = self.cheb_coeffs[(a * self.n_mode + k) * self.r_right + b];
                }
                out[a * self.r_right + b] = clenshaw_eval_unit(&fiber, z);
            }
        }
        out
    }
}

/// Tier-3 Oversampled `rect_maxvol` Chebyshev Tensor-Train Cross Surrogate for high dimensions (`D >= 2`).
#[derive(Debug, Clone)]
pub struct ChebyshevTTCross {
    pub bounds: Vec<(f64, f64)>,
    pub degree: usize,
    pub cores: Vec<TTCore>,
    pub pricer_calls: usize,
    pub max_pivot_cond: f64,
}

/// Simple deterministic xorshift64* PRNG (zero external dependencies).
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

/// Thin pivoted QR / column-pivoted Gram-Schmidt (`rect_maxvol`-style greedy volume selection)
/// selecting up to `k_sel` well-conditioned row indices from an `m x r` matrix `mat` (row-major).
fn select_rect_maxvol_rows(mat: &[f64], m: usize, r: usize, k_sel: usize) -> Vec<usize> {
    let k_target = k_sel.min(m);
    let mut selected = Vec::with_capacity(k_target);
    let mut used = vec![false; m];
    // Residual rows (copy)
    let mut res = mat.to_vec();

    for _ in 0..k_target {
        // Pick row with maximum residual L2 norm (greedy volume / leverage pivot)
        let mut best_row = None;
        let mut best_norm2 = -1.0_f64;
        for i in 0..m {
            if used[i] {
                continue;
            }
            let row = &res[i * r..(i + 1) * r];
            let n2: f64 = row.iter().map(|v| v * v).sum();
            if n2 > best_norm2 {
                best_norm2 = n2;
                best_row = Some(i);
            }
        }
        let Some(piv) = best_row else { break };
        used[piv] = true;
        selected.push(piv);

        if best_norm2 <= 1e-24 {
            continue;
        }
        // Orthogonalize remaining rows against the chosen pivot row
        let inv_n = 1.0 / best_norm2.sqrt();
        let mut q = vec![0.0; r];
        for j in 0..r {
            q[j] = res[piv * r + j] * inv_n;
        }
        for i in 0..m {
            if used[i] {
                continue;
            }
            let row = &mut res[i * r..(i + 1) * r];
            let dot: f64 = row.iter().zip(&q).map(|(a, b)| a * b).sum();
            for j in 0..r {
                row[j] -= dot * q[j];
            }
        }
    }
    selected
}

/// Compute SVD-truncated Moore-Penrose pseudoinverse `A^+` of an `m x n` matrix `A` (row-major),
/// zeroing singular values below `tol = noise_floor * sigma_max` (or `noise_floor`).
/// Returns `(A_pinv (n x m), effective_rank, condition_number)`.
fn truncated_pinv_via_normal_jacobi(
    a: &[f64],
    m: usize,
    n: usize,
    noise_floor: f64,
) -> (Vec<f64>, usize, f64) {
    // Symmetric Gram matrix G = A^T A (n x n)
    let mut g = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for r in 0..m {
                s += a[r * n + i] * a[r * n + j];
            }
            g[i * n + j] = s;
            g[j * n + i] = s;
        }
    }

    // Jacobi eigendecomposition of symmetric n x n matrix G = V diag(lam) V^T
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..40 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let gpq = g[p * n + q];
                max_off = max_off.max(gpq.abs());
                if gpq.abs() <= 1e-15 {
                    continue;
                }
                let gpp = g[p * n + p];
                let gqq = g[q * n + q];
                let tau = (gqq - gpp) / (2.0 * gpq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                g[p * n + p] = gpp - t * gpq;
                g[q * n + q] = gqq + t * gpq;
                g[p * n + q] = 0.0;
                g[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let gkp = g[k * n + p];
                    let gkq = g[k * n + q];
                    g[k * n + p] = c * gkp - s * gkq;
                    g[p * n + k] = g[k * n + p];
                    g[k * n + q] = s * gkp + c * gkq;
                    g[q * n + k] = g[k * n + q];
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }

    let sigmas: Vec<f64> = (0..n).map(|i| g[i * n + i].max(0.0).sqrt()).collect();
    let sigma_max = sigmas.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = (sigma_max * noise_floor).max(noise_floor).max(1e-14);

    let mut eff_rank = 0usize;
    let mut sigma_min_kept = f64::INFINITY;
    for &s in &sigmas {
        if s > cutoff {
            eff_rank += 1;
            sigma_min_kept = sigma_min_kept.min(s);
        }
    }
    let cond = if eff_rank > 0 && sigma_min_kept.is_finite() && sigma_min_kept > 0.0 {
        sigma_max / sigma_min_kept
    } else {
        1.0
    };

    // A^+ = V diag(1/s^2) V^T A^T  (n x m)
    // First compute M = V diag(inv_s2) V^T (n x n)
    let mut m_mat = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                if sigmas[k] > cutoff {
                    let inv_s2 = 1.0 / (sigmas[k] * sigmas[k]);
                    sum += v[i * n + k] * inv_s2 * v[j * n + k];
                }
            }
            m_mat[i * n + j] = sum;
        }
    }

    // A_pinv = M * A^T (n x m)
    let mut pinv = vec![0.0; n * m];
    for i in 0..n {
        for r in 0..m {
            let mut sum = 0.0;
            for j in 0..n {
                sum += m_mat[i * n + j] * a[r * n + j];
            }
            pinv[i * m + r] = sum;
        }
    }
    (pinv, eff_rank, cond)
}

impl ChebyshevTTCross {
    /// Build a Tier-3 Oversampled Chebyshev TT-Cross surrogate on `bounds = [(a_1, b_1), ..., (a_D, b_D)]`.
    ///
    /// Implements:
    /// 1. Deterministic Chebyshev anchor seeding (endpoints + midpoint + deterministic spread).
    /// 2. Oversampled `rect_maxvol` row/column pivot selection with SVD noise-floor truncation.
    /// 3. Live pivot condition-number monitoring (`max_pivot_cond`).
    /// 4. Per-mode DCT-I transform so evaluation uses fast O(D * N_1 * r^2) Clenshaw contractions.
    pub fn from_fn<F>(
        bounds: &[(f64, f64)],
        cfg: &TTCrossConfig,
        mut f: F,
    ) -> Result<Self, XvaError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let d = bounds.len();
        if d < 2 {
            return Err(XvaError::InvalidInput(
                "ChebyshevTTCross requires dimension D >= 2".into(),
            ));
        }
        if cfg.degree < 1 || cfg.max_rank < 1 {
            return Err(XvaError::InvalidInput(
                "degree and max_rank must be >= 1".into(),
            ));
        }
        let mut axes = Vec::with_capacity(d);
        for &(a, b) in bounds {
            axes.push(chebyshev_nodes(a, b, cfg.degree)?);
        }
        let n_mode = cfg.degree + 1;
        let _unit = chebyshev_nodes_unit(cfg.degree);
        let r_sel = (cfg.max_rank + cfg.oversample).min(n_mode);

        let mut rng = Rng64::new(cfg.seed);

        // Anchor-seeded right index sets J[k] for k = 0..=d:
        // J[d] = [[]] (empty suffix), J[k] holds multi-indices over modes k..d.
        let mut right_idx: Vec<Vec<Vec<usize>>> = vec![Vec::new(); d + 1];
        right_idx[d] = vec![vec![]];
        for k in (1..d).rev() {
            let suffix_len = d - k;
            let mut set: Vec<Vec<usize>> = Vec::with_capacity(r_sel);
            // Anchor 0: midpoint across all remaining modes
            set.push(vec![n_mode / 2; suffix_len]);
            // Anchor 1 & 2: boundary corners (0 and n_mode - 1)
            if r_sel >= 2 {
                set.push(vec![0; suffix_len]);
            }
            if r_sel >= 3 {
                set.push(vec![n_mode - 1; suffix_len]);
            }
            while set.len() < r_sel {
                let cand: Vec<usize> = (0..suffix_len).map(|_| rng.next_usize(n_mode)).collect();
                if !set.contains(&cand) {
                    set.push(cand);
                } else {
                    // Fallback deterministic spread
                    let idx_fill = set.len();
                    let fallback: Vec<usize> = (0..suffix_len)
                        .map(|m| (idx_fill * 3 + m * 5) % n_mode)
                        .collect();
                    if !set.contains(&fallback) {
                        set.push(fallback);
                    } else {
                        break;
                    }
                }
            }
            right_idx[k] = set;
        }

        // Left index sets I[k] for k = 0..=d: I[0] = [[]]
        let mut left_idx: Vec<Vec<Vec<usize>>> = vec![Vec::new(); d + 1];
        left_idx[0] = vec![vec![]];

        let mut pricer_calls = 0usize;
        let mut pt_buf = vec![0.0; d];
        let mut eval_grid = |multi: &[usize]| -> Result<f64, XvaError> {
            for m in 0..d {
                pt_buf[m] = axes[m][multi[m]];
            }
            pricer_calls += 1;
            let v = f(&pt_buf);
            if !v.is_finite() {
                return Err(XvaError::NonFiniteValue(format!(
                    "non-finite pricer value {v} at {pt_buf:?}"
                )));
            }
            Ok(v)
        };

        let mut max_pivot_cond = 1.0_f64;
        let mut raw_cores: Vec<(usize, usize, Vec<f64>)> = vec![(1, 1, vec![]); d];

        // Alternating sweeps: left-to-right updates I[k+1], right-to-left updates J[k]
        for sweep in 0..cfg.sweeps.max(1) {
            // Left-to-right sweep
            for k in 0..(d - 1) {
                let r_l = left_idx[k].len();
                let r_r = right_idx[k + 1].len();
                let rows = r_l * n_mode;
                let mut mat = vec![0.0; rows * r_r];
                let mut multi = vec![0usize; d];

                for (a, left_a) in left_idx[k].iter().enumerate().take(r_l) {
                    multi[..k].copy_from_slice(&left_a[..k]);
                    for mode_i in 0..n_mode {
                        multi[k] = mode_i;
                        let row_id = a * n_mode + mode_i;
                        for (b, right_b) in right_idx[k + 1].iter().enumerate().take(r_r) {
                            multi[k + 1..d].copy_from_slice(&right_b[..(d - k - 1)]);
                            mat[row_id * r_r + b] = eval_grid(&multi)?;
                        }
                    }
                }

                // Select oversampled rect_maxvol rows for I[k+1]
                let target_r = (cfg.max_rank + cfg.oversample).min(rows).min(r_r.max(cfg.max_rank));
                let piv_rows = select_rect_maxvol_rows(&mat, rows, r_r, target_r.max(1));

                let mut next_left = Vec::with_capacity(piv_rows.len());
                for &pr in &piv_rows {
                    let a = pr / n_mode;
                    let mode_i = pr % n_mode;
                    let mut prefix = left_idx[k][a].clone();
                    prefix.push(mode_i);
                    next_left.push(prefix);
                }
                left_idx[k + 1] = next_left;

                // Extract pivot submatrix P (piv_rows.len() x r_r) and form core G_k = mat * P^+
                let r_new = piv_rows.len();
                let mut p_sub = vec![0.0; r_new * r_r];
                for (pi, &pr) in piv_rows.iter().enumerate() {
                    p_sub[pi * r_r..(pi + 1) * r_r]
                        .copy_from_slice(&mat[pr * r_r..(pr + 1) * r_r]);
                }
                let (p_pinv, _eff_r, cond) =
                    truncated_pinv_via_normal_jacobi(&p_sub, r_new, r_r, cfg.noise_floor);
                max_pivot_cond = max_pivot_cond.max(cond);

                // G_k = mat (rows x r_r) * p_pinv (r_r x r_new) -> (rows x r_new)
                let mut core_vals = vec![0.0; rows * r_new];
                for r_id in 0..rows {
                    for c_id in 0..r_new {
                        let mut s = 0.0;
                        for j in 0..r_r {
                            s += mat[r_id * r_r + j] * p_pinv[j * r_new + c_id];
                        }
                        core_vals[r_id * r_new + c_id] = s;
                    }
                }
                raw_cores[k] = (r_l, r_new, core_vals);
            }

            // Final mode k = d - 1
            {
                let k = d - 1;
                let r_l = left_idx[k].len();
                let rows = r_l * n_mode;
                let mut core_vals = vec![0.0; rows];
                let mut multi = vec![0usize; d];
                for (a, left_a) in left_idx[k].iter().enumerate().take(r_l) {
                    multi[..k].copy_from_slice(&left_a[..k]);
                    for mode_i in 0..n_mode {
                        multi[k] = mode_i;
                        core_vals[a * n_mode + mode_i] = eval_grid(&multi)?;
                    }
                }
                raw_cores[k] = (r_l, 1, core_vals);
            }

            // Right-to-left sweep to refine J[k] (except after the final sweep)
            if sweep + 1 < cfg.sweeps {
                for k in (1..d).rev() {
                    let r_l = left_idx[k].len();
                    let r_r = right_idx[k + 1].len();
                    let cols = n_mode * r_r;
                    // Build transpose matrix (cols x r_l) so select_rect_maxvol_rows picks best columns!
                    let mut mat_t = vec![0.0; cols * r_l];
                    let mut multi = vec![0usize; d];

                    for mode_i in 0..n_mode {
                        multi[k] = mode_i;
                        for (b, right_b) in right_idx[k + 1].iter().enumerate().take(r_r) {
                            multi[k + 1..d].copy_from_slice(&right_b[..(d - k - 1)]);
                            let col_id = mode_i * r_r + b;
                            for (a, left_a) in left_idx[k].iter().enumerate().take(r_l) {
                                multi[..k].copy_from_slice(&left_a[..k]);
                                mat_t[col_id * r_l + a] = eval_grid(&multi)?;
                            }
                        }
                    }

                    let target_r = (cfg.max_rank + cfg.oversample).min(cols).min(r_l.max(cfg.max_rank));
                    let piv_cols = select_rect_maxvol_rows(&mat_t, cols, r_l, target_r.max(1));
                    let mut next_right = Vec::with_capacity(piv_cols.len());
                    for &pc in &piv_cols {
                        let mode_i = pc / r_r;
                        let b = pc % r_r;
                        let mut suffix = Vec::with_capacity(d - k);
                        suffix.push(mode_i);
                        suffix.extend_from_slice(&right_idx[k + 1][b]);
                        next_right.push(suffix);
                    }
                    right_idx[k] = next_right;
                }
            }
        }

        // Transform every core's mode-axis values into Chebyshev coefficients via 1D DCT-I
        let mut cores = Vec::with_capacity(d);
        for (r_l, r_r, vals) in raw_cores {
            let mut cheb_coeffs = vec![0.0; r_l * n_mode * r_r];
            let mut fiber = vec![0.0; n_mode];
            for a in 0..r_l {
                for b in 0..r_r {
                    for k in 0..n_mode {
                        fiber[k] = vals[(a * n_mode + k) * r_r + b];
                    }
                    let c = dct1_chebyshev_coeffs(&fiber)?;
                    for k in 0..n_mode {
                        cheb_coeffs[(a * n_mode + k) * r_r + b] = c[k];
                    }
                }
            }
            cores.push(TTCore {
                r_left: r_l,
                n_mode,
                r_right: r_r,
                cheb_coeffs,
            });
        }

        Ok(Self {
            bounds: bounds.to_vec(),
            degree: cfg.degree,
            cores,
            pricer_calls,
            max_pivot_cond,
        })
    }

    pub fn eval(&self, x: &[f64]) -> Result<f64, XvaError> {
        if x.len() != self.bounds.len() {
            return Err(XvaError::InvalidInput(format!(
                "expected point of dim {}, got {}",
                self.bounds.len(),
                x.len()
            )));
        }
        // Contract row vector `v` (length r_left) left-to-right across TT cores
        let mut v = vec![1.0_f64];
        for (k, core) in self.cores.iter().enumerate() {
            let (a, b) = self.bounds[k];
            let z = map_to_unit(x[k], a, b);
            let m = core.eval_matrix(z);
            let mut next_v = vec![0.0; core.r_right];
            for r in 0..core.r_right {
                let mut sum = 0.0;
                for l in 0..core.r_left {
                    sum += v[l] * m[l * core.r_right + r];
                }
                next_v[r] = sum;
            }
            v = next_v;
        }
        Ok(v[0])
    }

    /// Distribution-free held-out validation certificate (Upgrade 3):
    /// Evaluates true pricer `f` on `val_points` (`k_val` independent samples from `Z_t`)
    /// and returns exact order-statistic coverage confidence `1 - (1 - delta)^{k_val}`.
    pub fn certify<F>(
        &self,
        val_points: &[Vec<f64>],
        delta: f64,
        mut f: F,
    ) -> Result<ValidationCertificate, XvaError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        if val_points.is_empty() {
            return Err(XvaError::InvalidInput(
                "val_points must be non-empty".into(),
            ));
        }
        if !delta.is_finite() || delta <= 0.0 || delta >= 1.0 {
            return Err(XvaError::InvalidInput("delta must be in (0, 1)".into()));
        }
        let mut max_err = 0.0_f64;
        let mut sum_err = 0.0_f64;
        for pt in val_points {
            let truth = f(pt);
            let approx = self.eval(pt)?;
            let err = (truth - approx).abs();
            max_err = max_err.max(err);
            sum_err += err;
        }
        let k_val = val_points.len();
        let confidence = 1.0 - (1.0 - delta).powi(k_val as i32);
        Ok(ValidationCertificate {
            k_val,
            max_err,
            mean_err: sum_err / (k_val as f64),
            delta,
            confidence,
            pricer_calls: self.pricer_calls + k_val,
            max_pivot_cond: self.max_pivot_cond,
        })
    }
}
