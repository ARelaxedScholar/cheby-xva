#![forbid(unsafe_code)]

pub mod chebyshev;
pub mod pricers;
pub mod risk;
pub mod smolyak;
pub mod tt_cross;

pub use chebyshev::{
    chebyshev_derivative_coeffs, chebyshev_nodes, chebyshev_nodes_unit, clenshaw_eval_unit,
    dct1_chebyshev_coeffs, lebesgue_constant_1d, map_from_unit, map_to_unit, Chebyshev1D,
    Chebyshev2D, PiecewiseChebyshev1D, XvaError,
};
pub use risk::{
    compute_cva, compute_cva_delta, compute_dva, compute_exposure_metrics, compute_fva,
    compute_isda_simm_mva, compute_negative_exposure_metrics, netting_set_exposures,
    ExposureMetrics, FvaBreakdown,
};
pub use smolyak::{cc_node_count, cc_nodes_unit, SmolyakGrid};
pub use tt_cross::{ChebyshevTTCross, TTCore, TTCrossConfig, ValidationCertificate};

#[cfg(feature = "python")]
mod python_bindings {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    fn to_py_err(e: XvaError) -> PyErr {
        PyValueError::new_err(e.to_string())
    }

    #[pyclass(name = "ExposureMetrics")]
    #[derive(Clone)]
    struct PyExposureMetrics {
        #[pyo3(get)]
        ee: f64,
        #[pyo3(get)]
        pfe: f64,
        #[pyo3(get)]
        ces: f64,
        #[pyo3(get)]
        alpha: f64,
        #[pyo3(get)]
        n_paths: usize,
    }

    #[pymethods]
    impl PyExposureMetrics {
        fn __repr__(&self) -> String {
            format!(
                "ExposureMetrics(ee={:.6}, pfe={:.6}, ces={:.6}, alpha={:.3}, n_paths={})",
                self.ee, self.pfe, self.ces, self.alpha, self.n_paths
            )
        }
    }

    #[pyclass(name = "FvaBreakdown")]
    #[derive(Clone)]
    struct PyFvaBreakdown {
        #[pyo3(get)]
        fca: f64,
        #[pyo3(get)]
        fba: f64,
        #[pyo3(get)]
        fva: f64,
    }

    #[pymethods]
    impl PyFvaBreakdown {
        fn __repr__(&self) -> String {
            format!(
                "FvaBreakdown(fca={:.6}, fba={:.6}, fva={:.6})",
                self.fca, self.fba, self.fva
            )
        }
    }

    #[pyclass(name = "ValidationCertificate")]
    #[derive(Clone)]
    struct PyValidationCertificate {
        #[pyo3(get)]
        k_val: usize,
        #[pyo3(get)]
        max_err: f64,
        #[pyo3(get)]
        mean_err: f64,
        #[pyo3(get)]
        delta: f64,
        #[pyo3(get)]
        confidence: f64,
        #[pyo3(get)]
        pricer_calls: usize,
        #[pyo3(get)]
        max_pivot_cond: f64,
    }

    #[pymethods]
    impl PyValidationCertificate {
        fn __repr__(&self) -> String {
            format!(
                "ValidationCertificate(k_val={}, max_err={:.6}, delta={:.4}, confidence={:.4}, pricer_calls={}, max_pivot_cond={:.2})",
                self.k_val, self.max_err, self.delta, self.confidence, self.pricer_calls, self.max_pivot_cond
            )
        }
    }

    #[pyclass(name = "Chebyshev1D")]
    struct PyChebyshev1D {
        inner: Chebyshev1D,
    }

    #[pymethods]
    impl PyChebyshev1D {
        #[staticmethod]
        fn from_node_values(a: f64, b: f64, values: Vec<f64>) -> PyResult<Self> {
            Ok(Self {
                inner: Chebyshev1D::from_node_values(a, b, &values).map_err(to_py_err)?,
            })
        }

        #[staticmethod]
        fn fit(a: f64, b: f64, degree: usize, pricer: &Bound<'_, PyAny>) -> PyResult<Self> {
            let nodes = chebyshev_nodes(a, b, degree).map_err(to_py_err)?;
            let mut vals = Vec::with_capacity(nodes.len());
            for x in nodes {
                let y: f64 = pricer.call1((x,))?.extract()?;
                vals.push(y);
            }
            Ok(Self {
                inner: Chebyshev1D::from_node_values(a, b, &vals).map_err(to_py_err)?,
            })
        }

        #[staticmethod]
        #[pyo3(signature = (a, b, target_tol, pricer, max_degree = 64))]
        fn adaptive_fit(
            a: f64,
            b: f64,
            target_tol: f64,
            pricer: &Bound<'_, PyAny>,
            max_degree: usize,
        ) -> PyResult<(Self, usize, f64)> {
            let mut py_err: Option<PyErr> = None;
            let res = Chebyshev1D::adaptive_from_fn(a, b, target_tol, max_degree, |x| {
                if py_err.is_some() {
                    return 0.0;
                }
                match pricer.call1((x,)).and_then(|v| v.extract::<f64>()) {
                    Ok(v) => v,
                    Err(e) => {
                        py_err = Some(e);
                        0.0
                    }
                }
            });
            if let Some(e) = py_err {
                return Err(e);
            }
            let (inner, calls, est) = res.map_err(to_py_err)?;
            Ok((Self { inner }, calls, est))
        }

        #[getter]
        fn degree(&self) -> usize {
            self.inner.degree()
        }

        #[getter]
        fn coeffs(&self) -> Vec<f64> {
            self.inner.coeffs.clone()
        }

        fn eval(&self, x: f64) -> f64 {
            self.inner.eval(x)
        }

        fn eval_batch(&self, xs: Vec<f64>) -> Vec<f64> {
            self.inner.eval_batch(&xs)
        }

        fn derivative(&self) -> PyResult<Self> {
            Ok(Self {
                inner: self.inner.derivative().map_err(to_py_err)?,
            })
        }
    }

    #[pyclass(name = "PiecewiseChebyshev1D")]
    struct PyPiecewiseChebyshev1D {
        inner: PiecewiseChebyshev1D,
    }

    #[pymethods]
    impl PyPiecewiseChebyshev1D {
        #[staticmethod]
        fn fit(
            a: f64,
            b: f64,
            breakpoints: Vec<f64>,
            degree_per_piece: usize,
            pricer: &Bound<'_, PyAny>,
        ) -> PyResult<Self> {
            let mut py_err: Option<PyErr> = None;
            let res = PiecewiseChebyshev1D::from_breakpoints(
                a,
                b,
                &breakpoints,
                degree_per_piece,
                |x| {
                    if py_err.is_some() {
                        return 0.0;
                    }
                    match pricer.call1((x,)).and_then(|v| v.extract::<f64>()) {
                        Ok(v) => v,
                        Err(e) => {
                            py_err = Some(e);
                            0.0
                        }
                    }
                },
            );
            if let Some(e) = py_err {
                return Err(e);
            }
            Ok(Self {
                inner: res.map_err(to_py_err)?,
            })
        }

        fn eval(&self, x: f64) -> f64 {
            self.inner.eval(x)
        }

        fn eval_batch(&self, xs: Vec<f64>) -> Vec<f64> {
            xs.into_iter().map(|x| self.inner.eval(x)).collect()
        }

        fn derivative(&self) -> PyResult<Self> {
            Ok(Self {
                inner: self.inner.derivative().map_err(to_py_err)?,
            })
        }
    }

    #[pyclass(name = "Chebyshev2D")]
    struct PyChebyshev2D {
        inner: Chebyshev2D,
    }

    #[pymethods]
    impl PyChebyshev2D {
        #[staticmethod]
        fn fit(
            ax: f64,
            bx: f64,
            ay: f64,
            by: f64,
            nx: usize,
            ny: usize,
            pricer: &Bound<'_, PyAny>,
        ) -> PyResult<Self> {
            let mut py_err: Option<PyErr> = None;
            let res = Chebyshev2D::from_fn(ax, bx, ay, by, nx, ny, |x, y| {
                if py_err.is_some() {
                    return 0.0;
                }
                match pricer.call1((x, y)).and_then(|v| v.extract::<f64>()) {
                    Ok(v) => v,
                    Err(e) => {
                        py_err = Some(e);
                        0.0
                    }
                }
            });
            if let Some(e) = py_err {
                return Err(e);
            }
            Ok(Self {
                inner: res.map_err(to_py_err)?,
            })
        }

        fn eval(&self, x: f64, y: f64) -> f64 {
            self.inner.eval(x, y)
        }

        fn eval_batch(&self, xs: Vec<f64>, ys: Vec<f64>) -> PyResult<Vec<f64>> {
            if xs.len() != ys.len() {
                return Err(PyValueError::new_err("xs and ys must have equal length"));
            }
            Ok(xs
                .into_iter()
                .zip(ys)
                .map(|(x, y)| self.inner.eval(x, y))
                .collect())
        }

        fn partial_x(&self) -> PyResult<Self> {
            Ok(Self {
                inner: self.inner.partial_x().map_err(to_py_err)?,
            })
        }

        fn partial_y(&self) -> PyResult<Self> {
            Ok(Self {
                inner: self.inner.partial_y().map_err(to_py_err)?,
            })
        }
    }

    #[pyclass(name = "SmolyakGrid")]
    struct PySmolyakGrid {
        inner: SmolyakGrid,
    }

    #[pymethods]
    impl PySmolyakGrid {
        #[staticmethod]
        fn fit(
            bounds: Vec<(f64, f64)>,
            accuracy: usize,
            pricer: &Bound<'_, PyAny>,
        ) -> PyResult<Self> {
            let mut py_err: Option<PyErr> = None;
            let res = SmolyakGrid::from_fn(&bounds, accuracy, |pt| {
                if py_err.is_some() {
                    return 0.0;
                }
                match pricer.call1((pt.to_vec(),)).and_then(|v| v.extract::<f64>()) {
                    Ok(v) => v,
                    Err(e) => {
                        py_err = Some(e);
                        0.0
                    }
                }
            });
            if let Some(e) = py_err {
                return Err(e);
            }
            Ok(Self {
                inner: res.map_err(to_py_err)?,
            })
        }

        #[getter]
        fn unique_pricer_calls(&self) -> usize {
            self.inner.unique_pricer_calls
        }

        fn eval(&self, x: Vec<f64>) -> PyResult<f64> {
            self.inner.eval(&x).map_err(to_py_err)
        }

        fn eval_batch(&self, points: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
            self.inner.eval_batch(&points).map_err(to_py_err)
        }
    }

    #[pyclass(name = "ChebyshevTTCross")]
    struct PyChebyshevTTCross {
        inner: ChebyshevTTCross,
    }

    #[pymethods]
    impl PyChebyshevTTCross {
        #[staticmethod]
        #[pyo3(signature = (bounds, pricer, degree = 8, max_rank = 6, oversample = 3, sweeps = 4, noise_floor = 1e-5, seed = 42))]
        #[allow(clippy::too_many_arguments)]
        fn fit(
            bounds: Vec<(f64, f64)>,
            pricer: &Bound<'_, PyAny>,
            degree: usize,
            max_rank: usize,
            oversample: usize,
            sweeps: usize,
            noise_floor: f64,
            seed: u64,
        ) -> PyResult<Self> {
            let cfg = TTCrossConfig {
                degree,
                max_rank,
                oversample,
                sweeps,
                noise_floor,
                seed,
            };
            let mut py_err: Option<PyErr> = None;
            let res = ChebyshevTTCross::from_fn(&bounds, &cfg, |pt| {
                if py_err.is_some() {
                    return 0.0;
                }
                match pricer.call1((pt.to_vec(),)).and_then(|v| v.extract::<f64>()) {
                    Ok(v) => v,
                    Err(e) => {
                        py_err = Some(e);
                        0.0
                    }
                }
            });
            if let Some(e) = py_err {
                return Err(e);
            }
            Ok(Self {
                inner: res.map_err(to_py_err)?,
            })
        }

        #[getter]
        fn pricer_calls(&self) -> usize {
            self.inner.pricer_calls
        }

        #[getter]
        fn max_pivot_cond(&self) -> f64 {
            self.inner.max_pivot_cond
        }

        fn eval(&self, x: Vec<f64>) -> PyResult<f64> {
            self.inner.eval(&x).map_err(to_py_err)
        }

        fn eval_batch(&self, points: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
            points
                .iter()
                .map(|p| self.inner.eval(p).map_err(to_py_err))
                .collect()
        }

        #[pyo3(signature = (val_points, pricer, delta = 0.01))]
        fn certify(
            &self,
            val_points: Vec<Vec<f64>>,
            pricer: &Bound<'_, PyAny>,
            delta: f64,
        ) -> PyResult<PyValidationCertificate> {
            let mut py_err: Option<PyErr> = None;
            let res = self.inner.certify(&val_points, delta, |pt| {
                if py_err.is_some() {
                    return 0.0;
                }
                match pricer.call1((pt.to_vec(),)).and_then(|v| v.extract::<f64>()) {
                    Ok(v) => v,
                    Err(e) => {
                        py_err = Some(e);
                        0.0
                    }
                }
            });
            if let Some(e) = py_err {
                return Err(e);
            }
            let c = res.map_err(to_py_err)?;
            Ok(PyValidationCertificate {
                k_val: c.k_val,
                max_err: c.max_err,
                mean_err: c.mean_err,
                delta: c.delta,
                confidence: c.confidence,
                pricer_calls: c.pricer_calls,
                max_pivot_cond: c.max_pivot_cond,
            })
        }
    }

    #[pyfunction]
    #[pyo3(name = "chebyshev_nodes")]
    fn py_chebyshev_nodes(a: f64, b: f64, degree: usize) -> PyResult<Vec<f64>> {
        chebyshev_nodes(a, b, degree).map_err(to_py_err)
    }

    #[pyfunction]
    #[pyo3(name = "compute_exposure_metrics", signature = (values, alpha = 0.95))]
    fn py_compute_exposure_metrics(values: Vec<f64>, alpha: f64) -> PyResult<PyExposureMetrics> {
        let m = compute_exposure_metrics(&values, alpha).map_err(to_py_err)?;
        Ok(PyExposureMetrics {
            ee: m.ee,
            pfe: m.pfe,
            ces: m.ces,
            alpha: m.alpha,
            n_paths: m.n_paths,
        })
    }

    #[pyfunction]
    #[pyo3(name = "netting_set_exposures", signature = (trade_values, vm_threshold = 0.0, mta = 0.0))]
    fn py_netting_set_exposures(
        trade_values: Vec<Vec<f64>>,
        vm_threshold: f64,
        mta: f64,
    ) -> PyResult<Vec<f64>> {
        netting_set_exposures(&trade_values, vm_threshold, mta).map_err(to_py_err)
    }

    #[pyfunction]
    #[pyo3(name = "compute_cva", signature = (ee_profile, discount_factors, pd_increments, lgd = 0.6))]
    fn py_compute_cva(
        ee_profile: Vec<f64>,
        discount_factors: Vec<f64>,
        pd_increments: Vec<f64>,
        lgd: f64,
    ) -> PyResult<f64> {
        compute_cva(&ee_profile, &discount_factors, &pd_increments, lgd).map_err(to_py_err)
    }

    #[pyfunction]
    #[pyo3(name = "compute_negative_exposure_metrics", signature = (values, alpha = 0.95))]
    fn py_compute_negative_exposure_metrics(
        values: Vec<f64>,
        alpha: f64,
    ) -> PyResult<PyExposureMetrics> {
        let m = compute_negative_exposure_metrics(&values, alpha).map_err(to_py_err)?;
        Ok(PyExposureMetrics {
            ee: m.ee,
            pfe: m.pfe,
            ces: m.ces,
            alpha: m.alpha,
            n_paths: m.n_paths,
        })
    }

    #[pyfunction]
    #[pyo3(name = "compute_dva", signature = (ene_profile, discount_factors, own_pd_increments, own_lgd = 0.6))]
    fn py_compute_dva(
        ene_profile: Vec<f64>,
        discount_factors: Vec<f64>,
        own_pd_increments: Vec<f64>,
        own_lgd: f64,
    ) -> PyResult<f64> {
        compute_dva(&ene_profile, &discount_factors, &own_pd_increments, own_lgd).map_err(to_py_err)
    }

    #[pyfunction]
    #[pyo3(name = "compute_fva")]
    fn py_compute_fva(
        ee_profile: Vec<f64>,
        ene_profile: Vec<f64>,
        discount_factors: Vec<f64>,
        dt_steps: Vec<f64>,
        borrow_spreads: Vec<f64>,
        lend_spreads: Vec<f64>,
    ) -> PyResult<PyFvaBreakdown> {
        let b = compute_fva(
            &ee_profile,
            &ene_profile,
            &discount_factors,
            &dt_steps,
            &borrow_spreads,
            &lend_spreads,
        )
        .map_err(to_py_err)?;
        Ok(PyFvaBreakdown {
            fca: b.fca,
            fba: b.fba,
            fva: b.fva,
        })
    }

    #[pyfunction]
    #[pyo3(name = "compute_cva_delta", signature = (spot_paths, delta_paths, s0, discount_factors, pd_increments, lgd = 0.6))]
    fn py_compute_cva_delta(
        spot_paths: Vec<Vec<f64>>,
        delta_paths: Vec<Vec<f64>>,
        s0: f64,
        discount_factors: Vec<f64>,
        pd_increments: Vec<f64>,
        lgd: f64,
    ) -> PyResult<f64> {
        compute_cva_delta(
            &spot_paths,
            &delta_paths,
            s0,
            &discount_factors,
            &pd_increments,
            lgd,
        )
        .map_err(to_py_err)
    }

    #[pyfunction]
    #[pyo3(name = "compute_isda_simm_mva", signature = (delta_paths, mpor_shocks, dt_steps, funding_spreads, alpha = 0.99))]
    fn py_compute_isda_simm_mva(
        delta_paths: Vec<Vec<f64>>,
        mpor_shocks: Vec<f64>,
        dt_steps: Vec<f64>,
        funding_spreads: Vec<f64>,
        alpha: f64,
    ) -> PyResult<f64> {
        compute_isda_simm_mva(&delta_paths, &mpor_shocks, &dt_steps, &funding_spreads, alpha)
            .map_err(to_py_err)
    }

    #[pymodule]
    fn _cheby_xva(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyExposureMetrics>()?;
        m.add_class::<PyFvaBreakdown>()?;
        m.add_class::<PyValidationCertificate>()?;
        m.add_class::<PyChebyshev1D>()?;
        m.add_class::<PyPiecewiseChebyshev1D>()?;
        m.add_class::<PyChebyshev2D>()?;
        m.add_class::<PySmolyakGrid>()?;
        m.add_class::<PyChebyshevTTCross>()?;
        m.add_function(wrap_pyfunction!(py_chebyshev_nodes, m)?)?;
        m.add_function(wrap_pyfunction!(py_compute_exposure_metrics, m)?)?;
        m.add_function(wrap_pyfunction!(py_compute_negative_exposure_metrics, m)?)?;
        m.add_function(wrap_pyfunction!(py_netting_set_exposures, m)?)?;
        m.add_function(wrap_pyfunction!(py_compute_cva, m)?)?;
        m.add_function(wrap_pyfunction!(py_compute_dva, m)?)?;
        m.add_function(wrap_pyfunction!(py_compute_fva, m)?)?;
        m.add_function(wrap_pyfunction!(py_compute_cva_delta, m)?)?;
        m.add_function(wrap_pyfunction!(py_compute_isda_simm_mva, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pricers::{bs_call, bs_call_delta, geom_basket_call, heston_call};
    use proptest::prelude::*;

    #[test]
    fn chebyshev_1d_exponential_convergence_and_exact_greeks() {
        let a = 60.0;
        let b = 140.0;
        let k = 100.0;
        let r = 0.02;
        let sigma = 0.20;
        let tau = 0.5;

        let cheb = Chebyshev1D::from_fn(a, b, 32, |s| bs_call(s, k, r, sigma, tau)).unwrap();
        let deriv = cheb.derivative().unwrap();

        let mut max_val_err = 0.0_f64;
        let mut max_delta_err = 0.0_f64;
        for i in 0..=200 {
            let s = a + (b - a) * (i as f64) / 200.0;
            max_val_err = max_val_err.max((cheb.eval(s) - bs_call(s, k, r, sigma, tau)).abs());
            max_delta_err =
                max_delta_err.max((deriv.eval(s) - bs_call_delta(s, k, r, sigma, tau)).abs());
        }
        // Full machine-precision check on analytic exp(x)
        let exp_cheb = Chebyshev1D::from_fn(-1.0, 1.0, 16, |x| x.exp()).unwrap();
        let exp_deriv = exp_cheb.derivative().unwrap();
        for i in 0..=100 {
            let x = -1.0 + 2.0 * (i as f64) / 100.0;
            assert!((exp_cheb.eval(x) - x.exp()).abs() < 1e-12);
            assert!((exp_deriv.eval(x) - x.exp()).abs() < 1e-11);
        }

        // BSM call check (A&S 7.1.26 norm_cdf has ~7.5e-8 floor -> ~1.5e-5 at S=140)
        assert!(max_val_err < 5e-5, "val err too large: {max_val_err}");
        assert!(max_delta_err < 5e-4, "delta err too large: {max_delta_err}");
    }

    #[test]
    fn adaptive_doubling_reuses_nodes_and_meets_tolerance() {
        let (cheb, calls, est_err) =
            Chebyshev1D::adaptive_from_fn(60.0, 140.0, 1e-4, 64, |s| {
                bs_call(s, 100.0, 0.02, 0.2, 0.5)
            })
            .unwrap();
        // Exact nested reuse: total calls must equal degree + 1!
        assert_eq!(calls, cheb.degree() + 1);
        assert!(est_err < 1e-4, "est_err={est_err}");
    }

    #[test]
    fn strike_splitting_beats_unsplit_near_expiry() {
        let a = 70.0;
        let b = 130.0;
        let k = 100.0;
        let tau = 0.02; // very near expiry -> sharp kink at K
        let unsplit = Chebyshev1D::from_fn(a, b, 16, |s| bs_call(s, k, 0.02, 0.2, tau)).unwrap();
        let split =
            PiecewiseChebyshev1D::from_breakpoints(a, b, &[k], 8, |s| bs_call(s, k, 0.02, 0.2, tau))
                .unwrap();

        let mut err_unsplit = 0.0_f64;
        let mut err_split = 0.0_f64;
        for i in 0..=400 {
            let s = a + (b - a) * (i as f64) / 400.0;
            let truth = bs_call(s, k, 0.02, 0.2, tau);
            err_unsplit = err_unsplit.max((unsplit.eval(s) - truth).abs());
            err_split = err_split.max((split.eval(s) - truth).abs());
        }
        assert!(
            err_split < err_unsplit * 0.25,
            "expected split ({err_split}) << unsplit ({err_unsplit})"
        );
    }

    #[test]
    fn chebyshev_2d_heston_and_partials() {
        let cheb2 = Chebyshev2D::from_fn(80.0, 120.0, 0.02, 0.12, 10, 8, |s, v| {
            heston_call(s, v, 100.0, 0.011, 2.3134, 0.0889, 0.9898, -0.7040, 0.5)
        })
        .unwrap();
        let truth = heston_call(103.5, 0.065, 100.0, 0.011, 2.3134, 0.0889, 0.9898, -0.7040, 0.5);
        let approx = cheb2.eval(103.5, 0.065);
        assert!((truth - approx).abs() < 1e-2, "truth={truth} approx={approx}");
        let dx = cheb2.partial_x().unwrap();
        let delta = dx.eval(103.5, 0.065);
        assert!(delta > 0.3 && delta < 0.9, "unexpected Heston delta: {delta}");
    }

    #[test]
    fn smolyak_sparse_grid_4d_basket() {
        let bounds = vec![(80.0, 120.0); 4];
        let sg = SmolyakGrid::from_fn(&bounds, 3, |pt| {
            geom_basket_call(pt, 100.0, 0.02, 0.25, 0.5, 0.5)
        })
        .unwrap();
        // Full tensor of degree 8 in 4D would be 9^4 = 6561; Smolyak level 3 is vastly smaller!
        assert!(
            sg.unique_pricer_calls < 600,
            "too many calls: {}",
            sg.unique_pricer_calls
        );
        let test_pt = vec![104.0, 96.0, 112.0, 91.0];
        let truth = geom_basket_call(&test_pt, 100.0, 0.02, 0.25, 0.5, 0.5);
        let approx = sg.eval(&test_pt).unwrap();
        assert!((truth - approx).abs() < 0.05, "truth={truth} approx={approx}");
    }

    #[test]
    fn tt_cross_5d_basket_with_certificate() {
        let bounds = vec![(80.0, 120.0); 5];
        let cfg = TTCrossConfig {
            degree: 6,
            max_rank: 5,
            oversample: 2,
            sweeps: 3,
            noise_floor: 1e-9,
            seed: 7,
        };
        let tt = ChebyshevTTCross::from_fn(&bounds, &cfg, |pt| {
            geom_basket_call(pt, 100.0, 0.02, 0.25, 0.5, 0.5)
        })
        .unwrap();
        let val_pts: Vec<Vec<f64>> = (0..100)
            .map(|i| {
                (0..5)
                    .map(|d| 85.0 + 30.0 * (((i * 37 + d * 19) % 97) as f64) / 97.0)
                    .collect()
            })
            .collect();
        let cert = tt
            .certify(&val_pts, 0.05, |pt| {
                geom_basket_call(pt, 100.0, 0.02, 0.25, 0.5, 0.5)
            })
            .unwrap();
        assert!(cert.confidence > 0.99);
        assert!(
            cert.max_err < 0.25,
            "TT-Cross 5D max_err too high: {}",
            cert.max_err
        );
    }

    #[test]
    fn dva_and_fva_bilateral_swap_book() {
        // Symmetric mark-to-market values [-20, -10, 0, 10, 20] -> EE = ENE = 6.0
        let mtm = vec![-20.0, -10.0, 0.0, 10.0, 20.0];
        let pos = compute_exposure_metrics(&mtm, 0.95).unwrap();
        let neg = compute_negative_exposure_metrics(&mtm, 0.95).unwrap();
        assert!((pos.ee - 6.0).abs() < 1e-12);
        assert!((neg.ee - 6.0).abs() < 1e-12);

        let dva = compute_dva(&[neg.ee, neg.ee], &[0.99, 0.98], &[0.01, 0.01], 0.6).unwrap();
        assert!(dva > 0.0);

        let fva = compute_fva(
            &[pos.ee, pos.ee],
            &[neg.ee, neg.ee],
            &[0.99, 0.98],
            &[0.5, 0.5],
            &[0.015, 0.015],
            &[0.008, 0.008],
        )
        .unwrap();
        assert!(fva.fca > fva.fba && (fva.fva - (fva.fca - fva.fba)).abs() < 1e-12);
    }

    #[test]
    fn rejects_nan_and_inf() {
        assert!(Chebyshev1D::from_node_values(0.0, 1.0, &[1.0, f64::NAN]).is_err());
        assert!(compute_exposure_metrics(&[1.0, f64::INFINITY], 0.95).is_err());
    }

    proptest! {
        // Property test of Proposition 1.1: empirical EE, PFE, CES errors NEVER exceed max |v_i - u_i|!
        #[test]
        fn prop_1_1_constant_1_exposure_bound(
            vals in proptest::collection::vec(-50.0_f64..150.0, 20..200),
            eps in 0.0_f64..5.0,
            alpha in 0.5_f64..0.99
        ) {
            let perturbed: Vec<f64> = vals
                .iter()
                .enumerate()
                .map(|(i, &v)| if i % 2 == 0 { v + eps } else { v - eps })
                .collect();
            let m1 = compute_exposure_metrics(&vals, alpha).unwrap();
            let m2 = compute_exposure_metrics(&perturbed, alpha).unwrap();
            let tol = eps + 1e-10;
            prop_assert!((m1.ee - m2.ee).abs() <= tol);
            prop_assert!((m1.pfe - m2.pfe).abs() <= tol);
            prop_assert!((m1.ces - m2.ces).abs() <= tol);
        }
    }
}
