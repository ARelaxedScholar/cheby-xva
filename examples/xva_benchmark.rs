use std::time::Instant;

use cheby_xva::pricers::{bs_call, bs_call_delta, geom_basket_call, heston_call, merton_jump_call};
use cheby_xva::{
    compute_cva, compute_cva_delta, compute_exposure_metrics, compute_isda_simm_mva, Chebyshev1D,
    Chebyshev2D, ChebyshevTTCross, PiecewiseChebyshev1D, SmolyakGrid, TTCrossConfig,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn main() {
    let n_paths = 10_000usize;
    let mut rng = Rng::new(202507);

    println!("=== cheby-xva Reproducible Benchmark Study (arXiv:2507.09004 + High-D Extensions) ===");
    println!("Outer Monte Carlo paths: {n_paths}\n");

    // 1. 1D Merton Jump-Diffusion Call (Strike-Split Chebyshev vs Full Re-Evaluation)
    {
        let s0 = 3825.33;
        let k = 3825.33;
        let r = 0.011;
        let mu = 0.11;
        let sigma = 0.1483;
        let lambda = 1.2998;
        let gamma = -0.1475;
        let delta = 0.1331;
        let t_sim = 0.5_f64;
        let tau = 0.5;

        let spots: Vec<f64> = (0..n_paths)
            .map(|_| s0 * ((mu - 0.5 * 0.2 * 0.2) * t_sim + 0.2 * t_sim.sqrt() * rng.normal()).exp())
            .collect();
        let s_min = spots.iter().copied().fold(f64::INFINITY, f64::min);
        let s_max = spots.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let t0 = Instant::now();
        let exact: Vec<f64> = spots
            .iter()
            .map(|&s| merton_jump_call(s, k, r, sigma, lambda, gamma, delta, tau, 25))
            .collect();
        let dt_full = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let surr = PiecewiseChebyshev1D::from_breakpoints(s_min, s_max, &[k], 10, |s| {
            merton_jump_call(s, k, r, sigma, lambda, gamma, delta, tau, 25)
        })
        .unwrap();
        let approx: Vec<f64> = spots.iter().map(|&s| surr.eval(s)).collect();
        let dt_cheb = t1.elapsed().as_secs_f64() * 1000.0;

        let m_ex = compute_exposure_metrics(&exact, 0.95).unwrap();
        let m_ap = compute_exposure_metrics(&approx, 0.95).unwrap();
        let max_pt = exact
            .iter()
            .zip(&approx)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "[1D Merton Jump-Diff] Full={dt_full:.2} ms | Cheby={dt_cheb:.2} ms | Speedup={:.1}x | Linf={max_pt:.4} | dEE={:.4} | dPFE95={:.4} | dCES95={:.4}",
            dt_full / dt_cheb,
            (m_ex.ee - m_ap.ee).abs(),
            (m_ex.pfe - m_ap.pfe).abs(),
            (m_ex.ces - m_ap.ces).abs()
        );
    }

    // 2. 2D Heston Stochastic Volatility Call (Chebyshev2D vs Full Re-Evaluation)
    {
        let s0 = 100.0;
        let v0 = 0.065;
        let k = 100.0;
        let r = 0.011;
        let kappa = 2.3134;
        let theta = 0.0889;
        let eta = 0.9898;
        let rho = -0.7040;
        let tau = 0.5;

        let mut pts_s = Vec::with_capacity(n_paths);
        let mut pts_v = Vec::with_capacity(n_paths);
        for _ in 0..n_paths {
            let z1 = rng.normal();
            let z2 = rho * z1 + (1.0 - rho * rho).sqrt() * rng.normal();
            let s = (s0 * (0.04 + 0.18 * z1).exp()).clamp(60.0, 155.0);
            let v = (v0 + 0.025 * z2).clamp(0.015, 0.18);
            pts_s.push(s);
            pts_v.push(v);
        }

        let t0 = Instant::now();
        let exact: Vec<f64> = pts_s
            .iter()
            .zip(&pts_v)
            .map(|(&s, &v)| heston_call(s, v, k, r, kappa, theta, eta, rho, tau))
            .collect();
        let dt_full = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let cheb2 = Chebyshev2D::from_fn(60.0, 155.0, 0.015, 0.18, 12, 8, |s, v| {
            heston_call(s, v, k, r, kappa, theta, eta, rho, tau)
        })
        .unwrap();
        let approx: Vec<f64> = pts_s
            .iter()
            .zip(&pts_v)
            .map(|(&s, &v)| cheb2.eval(s, v))
            .collect();
        let dt_cheb = t1.elapsed().as_secs_f64() * 1000.0;

        let m_ex = compute_exposure_metrics(&exact, 0.95).unwrap();
        let m_ap = compute_exposure_metrics(&approx, 0.95).unwrap();
        let max_pt = exact
            .iter()
            .zip(&approx)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "[2D Heston SV Call  ] Full={dt_full:.2} ms | Cheby2D={dt_cheb:.2} ms | Speedup={:.1}x | Linf={max_pt:.4} | dEE={:.4} | dPFE95={:.4} | dCES95={:.4}",
            dt_full / dt_cheb,
            (m_ex.ee - m_ap.ee).abs(),
            (m_ex.pfe - m_ap.pfe).abs(),
            (m_ex.ces - m_ap.ces).abs()
        );
    }

    // 3. 4D Correlated Basket Call: Tier-2 Smolyak Sparse Grid
    {
        let bounds = vec![(75.0, 130.0); 4];
        let pts: Vec<Vec<f64>> = (0..n_paths)
            .map(|_| {
                let common = rng.normal();
                (0..4)
                    .map(|_| {
                        let z = 0.7 * common + 0.714 * rng.normal();
                        (100.0 * (0.14 * z).exp()).clamp(75.0, 130.0)
                    })
                    .collect()
            })
            .collect();

        let exact: Vec<f64> = pts
            .iter()
            .map(|p| geom_basket_call(p, 100.0, 0.02, 0.25, 0.5, 0.5))
            .collect();

        let t1 = Instant::now();
        let sg = SmolyakGrid::from_fn(&bounds, 3, |p| {
            geom_basket_call(p, 100.0, 0.02, 0.25, 0.5, 0.5)
        })
        .unwrap();
        let approx = sg.eval_batch(&pts).unwrap();
        let dt_sg = t1.elapsed().as_secs_f64() * 1000.0;

        let m_ex = compute_exposure_metrics(&exact, 0.95).unwrap();
        let m_ap = compute_exposure_metrics(&approx, 0.95).unwrap();
        let max_pt = exact
            .iter()
            .zip(&approx)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "[4D Smolyak Sparse  ] Calls={} (vs {n_paths} full, {:.1}x fewer) | Time={dt_sg:.2} ms | Linf={max_pt:.4} | dEE={:.4} | dPFE95={:.4} | dCES95={:.4}",
            sg.unique_pricer_calls,
            (n_paths as f64) / (sg.unique_pricer_calls as f64),
            (m_ex.ee - m_ap.ee).abs(),
            (m_ex.pfe - m_ap.pfe).abs(),
            (m_ex.ces - m_ap.ces).abs()
        );
    }

    // 4. 6D Correlated Basket Call: Tier-3 Oversampled TT-Cross + Validation Certificate
    {
        let bounds = vec![(75.0, 130.0); 6];
        let pts: Vec<Vec<f64>> = (0..n_paths)
            .map(|_| {
                let common = rng.normal();
                (0..6)
                    .map(|_| {
                        let z = 0.7 * common + 0.714 * rng.normal();
                        (100.0 * (0.14 * z).exp()).clamp(75.0, 130.0)
                    })
                    .collect()
            })
            .collect();

        let exact: Vec<f64> = pts
            .iter()
            .map(|p| geom_basket_call(p, 100.0, 0.02, 0.25, 0.5, 0.5))
            .collect();

        let cfg = TTCrossConfig {
            degree: 6,
            max_rank: 5,
            oversample: 2,
            sweeps: 3,
            noise_floor: 1e-5,
            seed: 42,
        };
        let t1 = Instant::now();
        let tt = ChebyshevTTCross::from_fn(&bounds, &cfg, |p| {
            geom_basket_call(p, 100.0, 0.02, 0.25, 0.5, 0.5)
        })
        .unwrap();
        let cert = tt
            .certify(&pts[..250], 0.02, |p| {
                geom_basket_call(p, 100.0, 0.02, 0.25, 0.5, 0.5)
            })
            .unwrap();
        let approx: Vec<f64> = pts.iter().map(|p| tt.eval(p).unwrap()).collect();
        let dt_tt = t1.elapsed().as_secs_f64() * 1000.0;

        let m_ex = compute_exposure_metrics(&exact, 0.95).unwrap();
        let m_ap = compute_exposure_metrics(&approx, 0.95).unwrap();
        println!(
            "[6D TT-Cross+Cert   ] Calls={} (vs 7^6=117649 tensor) | Time={dt_tt:.2} ms | CertMax={:.4} (conf={:.3}, cond={:.1}) | dEE={:.4} | dPFE95={:.4} | dCES95={:.4}",
            cert.pricer_calls,
            cert.max_err,
            cert.confidence,
            cert.max_pivot_cond,
            (m_ex.ee - m_ap.ee).abs(),
            (m_ex.pfe - m_ap.pfe).abs(),
            (m_ex.ces - m_ap.ces).abs()
        );
    }

    // 5. CVA, CVA Delta, and ISDA-SIMM MVA (Analytical vs Chebyshev Greeks)
    {
        let s0 = 100.0;
        let k = 100.0;
        let r = 0.02;
        let sigma = 0.20;
        let steps = 12usize;
        let mut spot_paths = Vec::with_capacity(steps);
        let mut exact_deltas = Vec::with_capacity(steps);
        let mut cheb_deltas = Vec::with_capacity(steps);
        let mut ee_exact = Vec::with_capacity(steps);
        let mut ee_cheb = Vec::with_capacity(steps);
        let mut dfs = Vec::with_capacity(steps);
        let mut dpd = Vec::with_capacity(steps);
        let mut dts = Vec::with_capacity(steps);
        let mut fs = Vec::with_capacity(steps);

        for u in 1..=steps {
            let t = (u as f64) / (steps as f64);
            let tau = (1.0 - t).max(1.0 / 24.0);
            let s_u: Vec<f64> = (0..n_paths)
                .map(|_| (s0 * ((r - 0.5 * sigma * sigma) * t + sigma * t.sqrt() * rng.normal()).exp()).clamp(40.0, 220.0))
                .collect();
            let c1 = Chebyshev1D::from_fn(40.0, 220.0, 16, |s| bs_call(s, k, r, sigma, tau)).unwrap();
            let dc1 = c1.derivative().unwrap();

            let v_ex: Vec<f64> = s_u.iter().map(|&s| bs_call(s, k, r, sigma, tau)).collect();
            let v_ch = c1.eval_batch(&s_u);
            let d_ex: Vec<f64> = s_u.iter().map(|&s| bs_call_delta(s, k, r, sigma, tau)).collect();
            let d_ch = dc1.eval_batch(&s_u);

            ee_exact.push(compute_exposure_metrics(&v_ex, 0.95).unwrap().ee);
            ee_cheb.push(compute_exposure_metrics(&v_ch, 0.95).unwrap().ee);
            spot_paths.push(s_u);
            exact_deltas.push(d_ex);
            cheb_deltas.push(d_ch);
            dfs.push((-r * t).exp());
            dpd.push(0.05 / (steps as f64));
            dts.push(1.0 / (steps as f64));
            fs.push(0.01);
        }

        let shocks: Vec<f64> = (0..1000).map(|_| 100.0 * 0.20 * (10.0_f64 / 252.0).sqrt() * rng.normal()).collect();
        let cva_ex = compute_cva(&ee_exact, &dfs, &dpd, 0.6).unwrap();
        let cva_ch = compute_cva(&ee_cheb, &dfs, &dpd, 0.6).unwrap();
        let cd_ex = compute_cva_delta(&spot_paths, &exact_deltas, s0, &dfs, &dpd, 0.6).unwrap();
        let cd_ch = compute_cva_delta(&spot_paths, &cheb_deltas, s0, &dfs, &dpd, 0.6).unwrap();
        let mva_ex = compute_isda_simm_mva(&exact_deltas, &shocks, &dts, &fs, 0.99).unwrap();
        let mva_ch = compute_isda_simm_mva(&cheb_deltas, &shocks, &dts, &fs, 0.99).unwrap();

        println!(
            "[CVA & Greeks       ] CVA: exact={cva_ex:.5} vs cheby={cva_ch:.5} | CVA-Delta: exact={cd_ex:.5} vs cheby={cd_ch:.5} | ISDA-MVA: exact={mva_ex:.5} vs cheby={mva_ch:.5}"
        );
    }
}
