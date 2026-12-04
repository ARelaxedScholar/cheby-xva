use std::collections::HashMap;
use std::f64::consts::PI;

use crate::chebyshev::{clenshaw_eval_unit, dct1_chebyshev_coeffs, map_from_unit, map_to_unit, XvaError};

/// Nested Clenshaw-Curtis 1D node count for 1-based Smolyak level `i >= 1`:
/// `m(1) = 1`, `m(i) = 2^(i - 1) + 1` for `i >= 2`.
pub fn cc_node_count(level: usize) -> usize {
    if level <= 1 {
        1
    } else {
        (1usize << (level - 1)) + 1
    }
}

/// Nested Clenshaw-Curtis 1D nodes on `[-1, 1]` for 1-based level `i >= 1`.
pub fn cc_nodes_unit(level: usize) -> Vec<f64> {
    if level <= 1 {
        return vec![0.0];
    }
    let degree = 1usize << (level - 1);
    let nf = degree as f64;
    (0..=degree).map(|k| (PI * (k as f64) / nf).cos()).collect()
}

fn binomial(n: usize, k: usize) -> i64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res: i64 = 1;
    for i in 0..k {
        res = res * ((n - i) as i64) / ((i + 1) as i64);
    }
    res
}

/// Generate all 1-based multi-indices `i = (i_1, ..., i_d)` with `i_k >= 1`
/// and `sum(i) == target_sum`.
fn gen_multi_indices(dim: usize, target_sum: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = vec![1usize; dim];
    fn rec(pos: usize, rem: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        let dim = cur.len();
        if pos + 1 == dim {
            cur[pos] = rem;
            out.push(cur.clone());
            return;
        }
        let min_rest = dim - pos - 1;
        for val in 1..=(rem - min_rest) {
            cur[pos] = val;
            rec(pos + 1, rem - val, cur, out);
        }
    }
    if target_sum >= dim {
        rec(0, target_sum, &mut cur, &mut out);
    }
    out
}

/// Canonical integer key for a nested Clenshaw-Curtis node at level `i`, index `k`,
/// mapped onto a common dyadic grid of resolution `2^(max_level - 1)` so identical
/// nested nodes across different Smolyak subgrids are evaluated ONLY ONCE!
fn dyadic_node_key(level: usize, k: usize, max_level: usize) -> usize {
    let fine_n = if max_level <= 1 {
        2usize
    } else {
        1usize << (max_level - 1)
    };
    if level <= 1 {
        fine_n / 2
    } else {
        let deg = 1usize << (level - 1);
        k * (fine_n / deg)
    }
}

#[derive(Debug, Clone)]
struct TensorSubgrid {
    dims: Vec<usize>,
    comb_coeff: f64,
    /// Flat row-major Chebyshev coefficients of this tensor subgrid.
    coeffs: Vec<f64>,
}

/// Tier-2 Smolyak Sparse Grid Interpolant using nested Clenshaw-Curtis (Chebyshev-Lobatto)
/// rules for dimensions `D = 1..8`.
///
/// Satisfies the extended Theorem 2.1 of arXiv:2507.09004 (exact for deterministic pricers;
/// asymptotic `n^(1/2 - eps)` speedup for noisy inner MC pricers with polynomial Lebesgue stability).
#[derive(Debug, Clone)]
pub struct SmolyakGrid {
    pub bounds: Vec<(f64, f64)>,
    pub level: usize,
    pub unique_pricer_calls: usize,
    subgrids: Vec<TensorSubgrid>,
}

impl SmolyakGrid {
    /// Construct a Smolyak sparse-grid Chebyshev interpolant on `bounds = [(a_1, b_1), ..., (a_D, b_D)]`
    /// with Smolyak accuracy level `accuracy >= 0` (exact total degree `q = D + accuracy`).
    /// Deduplicates all shared nested Clenshaw-Curtis nodes across subgrids so `f` is called
    /// strictly once per unique sparse-grid node.
    pub fn from_fn<F>(bounds: &[(f64, f64)], accuracy: usize, mut f: F) -> Result<Self, XvaError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        if bounds.is_empty() {
            return Err(XvaError::InvalidInput("bounds must be non-empty".into()));
        }
        for (d, &(a, b)) in bounds.iter().enumerate() {
            if !a.is_finite() || !b.is_finite() || b <= a {
                return Err(XvaError::InvalidInput(format!(
                    "invalid domain on dim {d}: [{a}, {b}]"
                )));
            }
        }
        let dim = bounds.len();
        let q = dim + accuracy;
        let min_sum = dim.max(q.saturating_sub(dim - 1));
        let max_level = accuracy + 1;

        // Cache of unique nested nodes so pricer `f` is evaluated at most once per point
        let mut cache: HashMap<Vec<usize>, f64> = HashMap::new();
        let mut subgrids = Vec::new();
        let mut pt_buf = vec![0.0; dim];

        for s in min_sum..=q {
            let diff = q - s;
            let sign = if diff.is_multiple_of(2) { 1.0 } else { -1.0 };
            let comb_coeff = sign * (binomial(dim - 1, diff) as f64);
            if comb_coeff == 0.0 {
                continue;
            }
            for levels in gen_multi_indices(dim, s) {
                let dims: Vec<usize> = levels.iter().map(|&l| cc_node_count(l)).collect();
                let unit_axes: Vec<Vec<f64>> = levels.iter().map(|&l| cc_nodes_unit(l)).collect();
                let total: usize = dims.iter().product();
                let mut grid_vals = vec![0.0; total];

                // Enumerate Cartesian product of this subgrid
                let mut idx = vec![0usize; dim];
                for slot in &mut grid_vals {
                    let key: Vec<usize> = (0..dim)
                        .map(|d| dyadic_node_key(levels[d], idx[d], max_level))
                        .collect();
                    let val = if let Some(&cached) = cache.get(&key) {
                        cached
                    } else {
                        for d in 0..dim {
                            let (a, b) = bounds[d];
                            pt_buf[d] = map_from_unit(unit_axes[d][idx[d]], a, b);
                        }
                        let v = f(&pt_buf);
                        if !v.is_finite() {
                            return Err(XvaError::NonFiniteValue(format!(
                                "non-finite pricer value {v} at {pt_buf:?}"
                            )));
                        }
                        cache.insert(key, v);
                        v
                    };
                    *slot = val;

                    // Increment odometer
                    for d in (0..dim).rev() {
                        idx[d] += 1;
                        if idx[d] < dims[d] {
                            break;
                        }
                        idx[d] = 0;
                    }
                }

                // Separable 1D DCT-I along each axis
                let coeffs = separable_dct1(&grid_vals, &dims)?;
                subgrids.push(TensorSubgrid {
                    dims,
                    comb_coeff,
                    coeffs,
                });
            }
        }

        Ok(Self {
            bounds: bounds.to_vec(),
            level: accuracy,
            unique_pricer_calls: cache.len(),
            subgrids,
        })
    }

    pub fn dim(&self) -> usize {
        self.bounds.len()
    }

    pub fn eval(&self, x: &[f64]) -> Result<f64, XvaError> {
        if x.len() != self.bounds.len() {
            return Err(XvaError::InvalidInput(format!(
                "expected point of dim {}, got {}",
                self.bounds.len(),
                x.len()
            )));
        }
        let z: Vec<f64> = x
            .iter()
            .zip(&self.bounds)
            .map(|(&xi, &(a, b))| map_to_unit(xi, a, b))
            .collect();

        let mut total = 0.0;
        for sg in &self.subgrids {
            let val = separable_clenshaw(&sg.coeffs, &sg.dims, &z);
            total += sg.comb_coeff * val;
        }
        Ok(total)
    }

    pub fn eval_batch(&self, points: &[Vec<f64>]) -> Result<Vec<f64>, XvaError> {
        points.iter().map(|p| self.eval(p)).collect()
    }
}

/// Apply 1D DCT-I along every mode of a row-major tensor `data` with shape `dims`.
pub(crate) fn separable_dct1(data: &[f64], dims: &[usize]) -> Result<Vec<f64>, XvaError> {
    let mut cur = data.to_vec();
    let total = cur.len();
    let dim = dims.len();

    for axis in 0..dim {
        let n_axis = dims[axis];
        if n_axis <= 1 {
            continue;
        }
        let stride: usize = dims[axis + 1..].iter().product();
        let outer = total / (n_axis * stride);
        let mut next = vec![0.0; total];
        let mut fiber = vec![0.0; n_axis];

        for o in 0..outer {
            let base = o * n_axis * stride;
            for s in 0..stride {
                for k in 0..n_axis {
                    fiber[k] = cur[base + k * stride + s];
                }
                let c = dct1_chebyshev_coeffs(&fiber)?;
                for k in 0..n_axis {
                    next[base + k * stride + s] = c[k];
                }
            }
        }
        cur = next;
    }
    Ok(cur)
}

/// Evaluate a row-major Chebyshev coefficient tensor `coeffs` of shape `dims` at unit point `z in [-1, 1]^D`
/// by sequential 1D Clenshaw contraction from the last mode down to mode 0.
pub(crate) fn separable_clenshaw(coeffs: &[f64], dims: &[usize], z: &[f64]) -> f64 {
    let mut cur = coeffs.to_vec();
    for axis in (0..dims.len()).rev() {
        let n_axis = dims[axis];
        let outer = cur.len() / n_axis;
        let mut next = vec![0.0; outer];
        for o in 0..outer {
            let slice = &cur[o * n_axis..(o + 1) * n_axis];
            next[o] = clenshaw_eval_unit(slice, z[axis]);
        }
        cur = next;
    }
    cur[0]
}
