# Audit Dossier: `cheby-xva`

## 1. Refinement & Trust Boundary
- **Formal layer (`spec/invariants.dfy`, Dafny 4, zero `assume`, zero `{:axiom}`, zero `{:verify false}`):**
  Proves all discrete, combinatorial, and algebraic theorems over exact `real` and `nat`:
  - Positive-part and collateralized exposure 1-Lipschitzness (`PositivePart1Lipschitz`, `CollateralizedExposure1Lipschitz`).
  - Appendix C.4 Lemma 1 order-statistic contraction in `l_inf` (`Lemma1_OrderStatContractionLinf`, constructive multiset counting) and `l_1` inversion-swap majorization (`Lemma1_InversionSwapL1`).
  - Propositions 1.1 & 1.2 end-to-end constant-1 empirical exposure bounds (`Prop1_1_EmpiricalExposureBound`, `Prop1_1_ConcretePFE`, `Prop1_1_TotalErrorSplit`, `Prop1_2_AdaptiveErrorSplit`).
  - Multi-trade netting-set triangle bound (`NettingSetSumBound`) and multi-date CVA propagation (`CVA_TimeGridPropagation`).
  - Theorem 2.1 3-way error budget (`Thm2_1_ThreeWayErrorBudget`, covering both full-tensor and Smolyak relaxed-A4 stability) and union bound (`Thm2_1_UnionBound`).
  - Chebyshev algebraic core: exact Clenshaw equivalence (`ClenshawExactEquivalence`), Chebyshev-Lobatto nested doubling (`ChebyshevLobattoNesting`), exact derivative recurrence (`ChebPrimeEqualsKU`, `ChebyshevDerivativeIdentity`), and TT-SVD uniform coefficient truncation bound (`TT_SVD_UniformCoefficientBound`).
- **Continuous / analytic boundary:**
  Continuous-time SDEs, complex analyticity on Bernstein ellipses (Trefethen Thm 8.2 / Cor 1.3), and asymptotic CLT normality (Assumption A1) are proved in `arXiv:2507.09004`.
- **Implementation layer (`src/*.rs`, `#![forbid(unsafe_code)]`):**
  Executes over IEEE-754 `f64`, rejects `NaN` and `±Inf` at all entry points, and validates Proposition 1.1, Clenshaw, adaptive nesting, strike splitting, 2D Heston, 4D Smolyak, and 5D/6D TT-Cross via unit tests and `proptest`.
