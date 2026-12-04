# cheby-xva

Safe Rust implementation (with PyO3 Python bindings and a Dafny 4 formal proof) of **Certified Chebyshev, Smolyak Sparse-Grid, and Oversampled TT-Cross Acceleration for XVA and Counterparty Credit Exposure**, implementing **Demeterfi, Glau, & Wunderlich ([`arXiv:2507.09004`](https://arxiv.org/abs/2507.09004), Jul 2025)** plus high-dimensional Smolyak and certified TT-Cross extensions.

## Overview

Computing counterparty credit exposure profiles (Expected Exposure **EE**, Potential Future Exposure **PFE**, Credit Expected Shortfall **CES**), **CVA**, **CVA Delta**, and sensitivity-based **ISDA-SIMM MVA** via full Monte Carlo re-evaluation requires calling expensive derivative pricers across thousands of paths and time steps.

`cheby-xva` replaces inner pricer calls with a 3-tier uniform ($L^\infty$) surrogate architecture (zero `unsafe`, zero external linear-algebra crates, 100% CPU-native):

| Tier | Dimension D | Engine | Guarantee |
|---|---:|---|---|
| **Tier 1** | 1..3 | Chebyshev1D, PiecewiseChebyshev1D (strike splitting), adaptive nested doubling, Chebyshev2D | **Exact Theorem 2.1** (Dafny 4 proved) |
| **Tier 2** | 2..8 | SmolyakGrid (deduplicated nested Clenshaw-Curtis sparse grid) | **Extended Theorem 2.1** (relaxed A4 stability, Dafny 4 proved) |
| **Tier 3** | D >= 3 | ChebyshevTTCross (anchor-seeded oversampled rect_maxvol + SVD noise-floor truncation + live pivot condition monitor) | **A posteriori Prop. 1.1 + distribution-free ValidationCertificate** |

All three tiers feed into the same native Rust and Python risk engine:
- `compute_exposure_metrics` / `compute_negative_exposure_metrics`: empirical `EE` / `ENE`, `PFE_alpha`, and `CES_alpha` (exact Appendix B formulas).
- `netting_set_exposures`: multi-trade netting-set aggregation with bilateral CSA Variation Margin threshold and Minimum Transfer Amount (MTA).
- `compute_cva`, `compute_dva`, `compute_fva` (`FvaBreakdown { fca, fba, fva }`), `compute_cva_delta`, `compute_isda_simm_mva`: CVA, DVA, FVA, pathwise CVA Delta, and ISDA-SIMM dynamic initial margin valuation adjustment using exact analytical Chebyshev Greeks.

## Benchmarks (`cargo run --release --example xva_benchmark`)

Measured on CPU over `10,000` outer Monte Carlo scenarios:

| Benchmark | Full Re-Eval | cheby-xva Surrogate | Speedup / Call Reduction | Pointwise ‖V - U‖∞ | dEE | dPFE95 | dCES95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1D Merton Jump-Diffusion** (strike-split) | 21.80 ms | **0.42 ms** | **52.4x faster** | 0.0181 | 0.0001 | 0.0004 | 0.0063 |
| **2D Heston Stochastic Vol** (`Chebyshev2D`) | 536.51 ms | **8.56 ms** | **62.7x faster** | 0.0785 | 0.0005 | 0.0033 | 0.0033 |
| **4D Correlated Basket** (`SmolyakGrid`) | 10,000 calls | **137 unique calls** | **73.0x fewer calls** | 0.0953 | 0.0048 | 0.0308 | 0.0556 |
| **6D Correlated Basket** (ChebyshevTTCross) | 117,649 tensor | **6,893 calls** (incl. 250 cert) | **17.1x fewer vs tensor** | 0.0001 (99.4% conf.) | 0.0000 | 0.0000 | 0.0000 |

**Analytical Chebyshev Greeks (12-date BSM book, 10,000 paths):**
- **CVA:** exact `0.26860` vs. Chebyshev `0.26905`
- **CVA Delta:** exact `0.01739` vs. Chebyshev `0.01741`
- **ISDA-SIMM MVA:** exact `0.04897` vs. Chebyshev `0.04946`

## Formal Verification (Dafny 4)

[`spec/invariants.dfy`](spec/invariants.dfy) formally verifies every discrete, combinatorial, and algebraic theorem and lemma from `arXiv:2507.09004` with **834 verified, 0 errors, 0 `assume`, 0 `{:axiom}`, 0 `{:verify false}`** (`dafny verify --isolate-assertions`):

1. **Positive/Negative-Part & Collateralized Exposure Contraction:** `PositivePart1Lipschitz`, `NegativePart1Lipschitz`, `CollateralizedExposure1Lipschitz`.
2. **Lemma 1 (Appendix C.4, Order-Statistic Contraction):** Constructive multiset-counting proof of `Lemma1_OrderStatContractionLinf` (`max_k |a_s[k] - b_s[k]| <= eps`) and adjacent-inversion majorization `Lemma1_InversionSwapL1`.
3. **Proposition 1.1 & 1.2 (Constant-1 Exposure Transfer):** End-to-end `Prop1_1_EmpiricalExposureBound` for any convex-weighted quantile measure (EE, ENE, PFE, CES, SEM), `Prop1_1_ConcretePFE`, `Prop1_1_TotalErrorSplit`, and `Prop1_2_AdaptiveErrorSplit`.
4. **Desk Extensions:** `NettingSetSumBound` (multi-trade triangle bound), `CVA_TimeGridPropagation`, `DVA_TimeGridPropagation`, and `FVA_TimeGridPropagation`.
5. **Theorem 2.1 (3-Way Error Budget & Union Bound):** `Thm2_1_ThreeWayErrorBudget` (covering both full-tensor and Smolyak relaxed-(A4) Lebesgue stability) and `Thm2_1_UnionBound` (`P(A ∩ B ∩ C) >= 1 - 3*delta`).
6. **Chebyshev Algebraic Core:** `ClenshawExactEquivalence` (exact induction proving Clenshaw equals the Chebyshev series), `ChebyshevLobattoNesting` (justifying adaptive degree doubling reuse), `ChebPrimeEqualsKU` + `ChebyshevDerivativeIdentity` (justifying O(N) analytical Greeks), and `TT_SVD_UniformCoefficientBound`.

**Explicit Trust Boundary:** Continuous-time SDEs, complex analyticity on Bernstein ellipses (Trefethen Thm 8.2 / Cor 1.3), and asymptotic CLT normality (A1) are proved in `arXiv:2507.09004`. Dafny proves all discrete and algebraic theorems over exact `real`/`nat`; the safe Rust `f64` implementation (`#![forbid(unsafe_code)]`) rejects `NaN`/`Inf` and is property-tested via `proptest`. See [`AUDIT_DOSSIER.md`](AUDIT_DOSSIER.md).

## Python Quickstart

```python
import cheby_xva

# 1. Tier 1: Adaptive 1D Chebyshev (reuses nodes via nested doubling) + Free Greeks
surr, calls, est_err = cheby_xva.Chebyshev1D.adaptive_fit(60.0, 140.0, 1e-4, my_pricer)
delta_surr = surr.derivative()

# 2. Tier 1: Strike-split piecewise Chebyshev for near-expiry kinks
pw = cheby_xva.PiecewiseChebyshev1D.fit(60.0, 140.0, [100.0], 10, my_pricer)

# 3. Tier 2: Smolyak sparse grid for D = 3..8
sg = cheby_xva.SmolyakGrid.fit([(75.0, 130.0)] * 4, accuracy=3, pricer=my_4d_pricer)

# 4. Tier 3: Oversampled TT-Cross + distribution-free validation certificate for D >= 5
tt = cheby_xva.ChebyshevTTCross.fit([(75.0, 130.0)] * 6, my_6d_pricer, degree=6, max_rank=5)
cert = tt.certify(held_out_scenarios, my_6d_pricer, delta=0.02)

# 5. Exposure metrics, CVA, and ISDA-SIMM MVA
metrics = cheby_xva.compute_exposure_metrics(surr.eval_batch(spots), alpha=0.95)
```

## Rust Quickstart (Native Parity)

```rust
use cheby_xva::{compute_exposure_metrics, Chebyshev1D, SmolyakGrid};

let (surr, calls, est_err) = Chebyshev1D::adaptive_from_fn(60.0, 140.0, 1e-4, 64, my_pricer)?;
let delta = surr.derivative()?;
let metrics = compute_exposure_metrics(&surr.eval_batch(&spots), 0.95)?;
```

## Verification & Build Commands

```bash
# Formal verification (Dafny 4, zero assume, zero {:axiom})
dafny verify --isolate-assertions spec/invariants.dfy

# Rust lint, tests, and benchmarks
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example xva_benchmark

# Python bindings (PyO3 / maturin)
maturin develop --release
pytest -v
```

## References

See [`CITATION.cff`](CITATION.cff) for full citation metadata.
- Demeterfi, D., Glau, K., & Wunderlich, L. (2025). *Function approximations for counterparty credit exposure calculations*. [`arXiv:2507.09004`](https://arxiv.org/abs/2507.09004).
- Qin, Z., Lidiak, A., Gong, Z., Tang, G., Wakin, M. B., & Zhu, Z. (2022). *Error Analysis of Tensor-Train Cross Approximation*. NeurIPS.
- Osinsky, A. I. (2019). *Tensor Trains Approximation Estimates in the Chebyshev Norm*. Comput. Math. Math. Phys.
- Glau, K., Herold, P., Madan, D. B., & Pötz, C. (2019). *The Chebyshev Method for the Implied Volatility*. J. Comput. Finance.

## License

Dual-licensed under MIT or Apache-2.0.
