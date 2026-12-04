use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq)]
pub enum XvaError {
    InvalidInput(String),
    NonFiniteValue(String),
}

impl std::fmt::Display for XvaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            XvaError::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            XvaError::NonFiniteValue(msg) => write!(f, "non-finite value: {msg}"),
        }
    }
}

impl std::error::Error for XvaError {}

/// Chebyshev-Lobatto nodes on `[-1, 1]`: `zeta_k = cos(pi * k / degree)` for `k = 0..=degree`.
/// Note: `zeta_0 = 1.0` and `zeta_degree = -1.0`.
pub fn chebyshev_nodes_unit(degree: usize) -> Vec<f64> {
    if degree == 0 {
        return vec![0.0];
    }
    let n = degree as f64;
    (0..=degree).map(|k| (PI * (k as f64) / n).cos()).collect()
}

/// Map `z in [-1, 1]` to `[a, b]`: `0.5 * (a + b) + 0.5 * (b - a) * z`.
#[inline]
pub fn map_from_unit(z: f64, a: f64, b: f64) -> f64 {
    0.5 * (a + b) + 0.5 * (b - a) * z
}

/// Map `x in [a, b]` to `[-1, 1]`.
#[inline]
pub fn map_to_unit(x: f64, a: f64, b: f64) -> f64 {
    (2.0 * x - (a + b)) / (b - a)
}

/// Chebyshev-Lobatto nodes mapped to `[a, b]`.
pub fn chebyshev_nodes(a: f64, b: f64, degree: usize) -> Result<Vec<f64>, XvaError> {
    if !a.is_finite() || !b.is_finite() || b <= a {
        return Err(XvaError::InvalidInput(format!(
            "domain must satisfy finite a < b, got [{a}, {b}]"
        )));
    }
    Ok(chebyshev_nodes_unit(degree)
        .into_iter()
        .map(|z| map_from_unit(z, a, b))
        .collect())
}

/// Discrete Cosine Transform (DCT-I) converting values at Chebyshev-Lobatto nodes
/// `zeta_k = cos(pi * k / N)` into Chebyshev series coefficients `c_0..=c_N`.
pub fn dct1_chebyshev_coeffs(values: &[f64]) -> Result<Vec<f64>, XvaError> {
    if values.is_empty() {
        return Err(XvaError::InvalidInput("values must be non-empty".into()));
    }
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(XvaError::NonFiniteValue(format!(
                "non-finite node value at index {idx}: {v}"
            )));
        }
    }
    if values.len() == 1 {
        return Ok(vec![values[0]]);
    }
    let n = values.len() - 1;
    let nf = n as f64;
    let mut coeffs = vec![0.0; n + 1];
    for (j, c_j) in coeffs.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (k, &val) in values.iter().enumerate() {
            let weight = if k == 0 || k == n { 0.5 } else { 1.0 };
            let t_jk = (PI * ((j * k) as f64) / nf).cos();
            sum += weight * val * t_jk;
        }
        let scale = if j == 0 || j == n { 1.0 / nf } else { 2.0 / nf };
        *c_j = scale * sum;
    }
    Ok(coeffs)
}

/// O(N) backward-stable Clenshaw evaluation of `sum_{j=0}^N c_j T_j(z)` at `z in [-1, 1]`.
#[inline]
pub fn clenshaw_eval_unit(coeffs: &[f64], z: f64) -> f64 {
    if coeffs.is_empty() {
        return 0.0;
    }
    if coeffs.len() == 1 {
        return coeffs[0];
    }
    let mut b_next = 0.0;
    let mut b_next2 = 0.0;
    let two_z = 2.0 * z;
    for &c_j in coeffs[1..].iter().rev() {
        let b_j = c_j + two_z * b_next - b_next2;
        b_next2 = b_next;
        b_next = b_j;
    }
    coeffs[0] + z * b_next - b_next2
}

/// Analytical O(N) derivative coefficients of a 1D Chebyshev series on `[a, b]`.
/// Uses the exact recurrence `c'_{N-1} = 2*N*c_N`, `c'_{j-1} = c'_{j+1} + 2*j*c_j`,
/// halving `c'_0`, and scaling by `2 / (b - a)`.
pub fn chebyshev_derivative_coeffs(coeffs: &[f64], a: f64, b: f64) -> Result<Vec<f64>, XvaError> {
    if !a.is_finite() || !b.is_finite() || b <= a {
        return Err(XvaError::InvalidInput(format!(
            "domain must satisfy finite a < b, got [{a}, {b}]"
        )));
    }
    if coeffs.len() <= 1 {
        return Ok(vec![0.0]);
    }
    let n = coeffs.len() - 1;
    let mut d = vec![0.0; n];
    d[n - 1] = 2.0 * (n as f64) * coeffs[n];
    for j in (1..n).rev() {
        let next2 = if j + 1 < n { d[j + 1] } else { 0.0 };
        d[j - 1] = next2 + 2.0 * (j as f64) * coeffs[j];
    }
    d[0] *= 0.5;
    let chain = 2.0 / (b - a);
    for v in &mut d {
        *v *= chain;
    }
    Ok(d)
}

/// Upper bound on the 1D Chebyshev-Lobatto Lebesgue constant: `(2 / pi) * ln(N + 1) + 1`.
pub fn lebesgue_constant_1d(degree: usize) -> f64 {
    (2.0 / PI) * ((degree + 1) as f64).ln() + 1.0
}

/// 1D Chebyshev interpolant on `[a, b]`.
#[derive(Debug, Clone)]
pub struct Chebyshev1D {
    pub a: f64,
    pub b: f64,
    pub coeffs: Vec<f64>,
}

impl Chebyshev1D {
    pub fn from_fn<F>(a: f64, b: f64, degree: usize, mut f: F) -> Result<Self, XvaError>
    where
        F: FnMut(f64) -> f64,
    {
        let nodes = chebyshev_nodes(a, b, degree)?;
        let vals: Vec<f64> = nodes.into_iter().map(&mut f).collect();
        Self::from_node_values(a, b, &vals)
    }

    pub fn from_node_values(a: f64, b: f64, values: &[f64]) -> Result<Self, XvaError> {
        if !a.is_finite() || !b.is_finite() || b <= a {
            return Err(XvaError::InvalidInput(format!(
                "domain must satisfy finite a < b, got [{a}, {b}]"
            )));
        }
        let coeffs = dct1_chebyshev_coeffs(values)?;
        Ok(Self { a, b, coeffs })
    }

    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        let z = map_to_unit(x, self.a, self.b);
        clenshaw_eval_unit(&self.coeffs, z)
    }

    pub fn eval_batch(&self, xs: &[f64]) -> Vec<f64> {
        xs.iter().map(|&x| self.eval(x)).collect()
    }

    /// Exact analytical derivative interpolant `U'(x)`.
    pub fn derivative(&self) -> Result<Self, XvaError> {
        let d_coeffs = chebyshev_derivative_coeffs(&self.coeffs, self.a, self.b)?;
        Ok(Self {
            a: self.a,
            b: self.b,
            coeffs: d_coeffs,
        })
    }

    /// Adaptive nested degree doubling (Section 4.2 of arXiv:2507.09004).
    /// Exploits `nodes(N) \subset nodes(2N)` to reuse every prior pricer evaluation,
    /// stopping as soon as `max_{100 pts} |I_{2N} - I_N| < target_tol` or `max_degree` is reached.
    /// Returns `(interpolant, total_pricer_calls, estimated_err)`.
    pub fn adaptive_from_fn<F>(
        a: f64,
        b: f64,
        target_tol: f64,
        max_degree: usize,
        mut f: F,
    ) -> Result<(Self, usize, f64), XvaError>
    where
        F: FnMut(f64) -> f64,
    {
        if !target_tol.is_finite() || target_tol <= 0.0 {
            return Err(XvaError::InvalidInput(
                "target_tol must be finite and > 0".into(),
            ));
        }
        if max_degree < 2 {
            return Err(XvaError::InvalidInput("max_degree must be >= 2".into()));
        }
        // Start at degree N = 1 (endpoints b and a)
        let mut n = 1usize;
        let mut vals = vec![f(b), f(a)];
        let mut calls = 2usize;
        let mut prev = Self::from_node_values(a, b, &vals)?;

        // 100 deterministic interior test points for a posteriori error estimation
        let test_pts: Vec<f64> = (1..=100)
            .map(|i| a + (b - a) * ((i as f64) / 101.0))
            .collect();

        let mut last_err = f64::INFINITY;
        while n * 2 <= max_degree {
            let n2 = n * 2;
            let mut next_vals = vec![0.0; n2 + 1];
            // Even indices k = 2*j reuse exact prior values (Chebyshev-Lobatto nesting!)
            for j in 0..=n {
                next_vals[2 * j] = vals[j];
            }
            // Odd indices k = 2*j + 1 are the only new pricer calls
            for j in 0..n {
                let k = 2 * j + 1;
                let z = (PI * (k as f64) / (n2 as f64)).cos();
                let x = map_from_unit(z, a, b);
                next_vals[k] = f(x);
                calls += 1;
            }
            let curr = Self::from_node_values(a, b, &next_vals)?;
            let err = test_pts
                .iter()
                .map(|&x| (curr.eval(x) - prev.eval(x)).abs())
                .fold(0.0_f64, f64::max);
            last_err = err;
            if err < target_tol {
                return Ok((curr, calls, err));
            }
            n = n2;
            vals = next_vals;
            prev = curr;
        }
        Ok((prev, calls, last_err))
    }
}

/// Piecewise 1D Chebyshev interpolant with domain splitting at kinks/strikes
/// (Appendix D.3 of arXiv:2507.09004).
#[derive(Debug, Clone)]
pub struct PiecewiseChebyshev1D {
    pub pieces: Vec<Chebyshev1D>,
}

impl PiecewiseChebyshev1D {
    /// Build a strike-split interpolant on `[a, b]` with interior breakpoints (e.g. `&[strike]`).
    /// Each sub-interval uses degree `degree_per_piece`.
    pub fn from_breakpoints<F>(
        a: f64,
        b: f64,
        breakpoints: &[f64],
        degree_per_piece: usize,
        mut f: F,
    ) -> Result<Self, XvaError>
    where
        F: FnMut(f64) -> f64,
    {
        if !a.is_finite() || !b.is_finite() || b <= a {
            return Err(XvaError::InvalidInput(format!(
                "domain must satisfy finite a < b, got [{a}, {b}]"
            )));
        }
        let mut knots = vec![a];
        let mut inner: Vec<f64> = breakpoints
            .iter()
            .copied()
            .filter(|&k| k.is_finite() && k > a && k < b)
            .collect();
        inner.sort_by(|u, v| u.total_cmp(v));
        inner.dedup_by(|u, v| (*u - *v).abs() <= 1e-12);
        knots.extend(inner);
        knots.push(b);

        let mut pieces = Vec::with_capacity(knots.len() - 1);
        for w in knots.windows(2) {
            pieces.push(Chebyshev1D::from_fn(w[0], w[1], degree_per_piece, &mut f)?);
        }
        Ok(Self { pieces })
    }

    pub fn eval(&self, x: f64) -> f64 {
        for (idx, p) in self.pieces.iter().enumerate() {
            if idx + 1 == self.pieces.len() || x <= p.b {
                return p.eval(x);
            }
        }
        0.0
    }

    pub fn derivative(&self) -> Result<Self, XvaError> {
        let mut derivs = Vec::with_capacity(self.pieces.len());
        for p in &self.pieces {
            derivs.push(p.derivative()?);
        }
        Ok(Self { pieces: derivs })
    }
}

/// 2D Full-Tensor Chebyshev interpolant on `[ax, bx] x [ay, by]` (e.g. Heston `(S, v)`).
#[derive(Debug, Clone)]
pub struct Chebyshev2D {
    pub ax: f64,
    pub bx: f64,
    pub ay: f64,
    pub by: f64,
    pub nx: usize,
    pub ny: usize,
    /// Row-major coefficients `c[ix * (ny + 1) + iy]`.
    pub coeffs: Vec<f64>,
}

impl Chebyshev2D {
    pub fn from_fn<F>(
        ax: f64,
        bx: f64,
        ay: f64,
        by: f64,
        nx: usize,
        ny: usize,
        mut f: F,
    ) -> Result<Self, XvaError>
    where
        F: FnMut(f64, f64) -> f64,
    {
        let xs = chebyshev_nodes(ax, bx, nx)?;
        let ys = chebyshev_nodes(ay, by, ny)?;
        let mut grid = vec![0.0; (nx + 1) * (ny + 1)];
        for (ix, &x) in xs.iter().enumerate() {
            for (iy, &y) in ys.iter().enumerate() {
                grid[ix * (ny + 1) + iy] = f(x, y);
            }
        }
        Self::from_grid_values(ax, bx, ay, by, nx, ny, &grid)
    }

    pub fn from_grid_values(
        ax: f64,
        bx: f64,
        ay: f64,
        by: f64,
        nx: usize,
        ny: usize,
        grid: &[f64],
    ) -> Result<Self, XvaError> {
        let expected = (nx + 1) * (ny + 1);
        if grid.len() != expected {
            return Err(XvaError::InvalidInput(format!(
                "expected {expected} grid values, got {}",
                grid.len()
            )));
        }
        // Step 1: 1D DCT-I along y for each x-row
        let mut temp = vec![0.0; expected];
        for ix in 0..=nx {
            let row = &grid[ix * (ny + 1)..(ix + 1) * (ny + 1)];
            let c_row = dct1_chebyshev_coeffs(row)?;
            temp[ix * (ny + 1)..(ix + 1) * (ny + 1)].copy_from_slice(&c_row);
        }
        // Step 2: 1D DCT-I along x for each y-column
        let mut coeffs = vec![0.0; expected];
        let mut col = vec![0.0; nx + 1];
        for iy in 0..=ny {
            for ix in 0..=nx {
                col[ix] = temp[ix * (ny + 1) + iy];
            }
            let c_col = dct1_chebyshev_coeffs(&col)?;
            for ix in 0..=nx {
                coeffs[ix * (ny + 1) + iy] = c_col[ix];
            }
        }
        Ok(Self {
            ax,
            bx,
            ay,
            by,
            nx,
            ny,
            coeffs,
        })
    }

    pub fn eval(&self, x: f64, y: f64) -> f64 {
        let zx = map_to_unit(x, self.ax, self.bx);
        let zy = map_to_unit(y, self.ay, self.by);
        // Evaluate along y for each x-mode, then Clenshaw along x
        let mut reduced = vec![0.0; self.nx + 1];
        for (ix, slot) in reduced.iter_mut().enumerate() {
            let row = &self.coeffs[ix * (self.ny + 1)..(ix + 1) * (self.ny + 1)];
            *slot = clenshaw_eval_unit(row, zy);
        }
        clenshaw_eval_unit(&reduced, zx)
    }

    /// Analytical partial derivative `dU / dx` (e.g. Heston Delta).
    pub fn partial_x(&self) -> Result<Self, XvaError> {
        let new_nx = self.nx.saturating_sub(1);
        let mut d_coeffs = vec![0.0; (new_nx + 1) * (self.ny + 1)];
        let mut col = vec![0.0; self.nx + 1];
        for iy in 0..=self.ny {
            for (ix, slot) in col.iter_mut().enumerate().take(self.nx + 1) {
                *slot = self.coeffs[ix * (self.ny + 1) + iy];
            }
            let dc = chebyshev_derivative_coeffs(&col, self.ax, self.bx)?;
            for (ix, &v) in dc.iter().enumerate() {
                d_coeffs[ix * (self.ny + 1) + iy] = v;
            }
        }
        Ok(Self {
            ax: self.ax,
            bx: self.bx,
            ay: self.ay,
            by: self.by,
            nx: new_nx,
            ny: self.ny,
            coeffs: d_coeffs,
        })
    }

    /// Analytical partial derivative `dU / dy` (e.g. Heston Vega / variance sensitivity).
    pub fn partial_y(&self) -> Result<Self, XvaError> {
        let new_ny = self.ny.saturating_sub(1);
        let mut d_coeffs = vec![0.0; (self.nx + 1) * (new_ny + 1)];
        for ix in 0..=self.nx {
            let row = &self.coeffs[ix * (self.ny + 1)..(ix + 1) * (self.ny + 1)];
            let dr = chebyshev_derivative_coeffs(row, self.ay, self.by)?;
            d_coeffs[ix * (new_ny + 1)..(ix + 1) * (new_ny + 1)].copy_from_slice(&dr);
        }
        Ok(Self {
            ax: self.ax,
            bx: self.bx,
            ay: self.ay,
            by: self.by,
            nx: self.nx,
            ny: new_ny,
            coeffs: d_coeffs,
        })
    }
}
