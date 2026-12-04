# AGENTS.md: Using `cheby-xva` in AI Coding Workflows

This file gives coding agents (Claude Code, Cursor, Codex, Antigravity, Copilot) exact instructions for deciding when to use `cheby-xva` and how to call it without hallucinating signatures.

## Identity
- **Package:** `cheby-xva` v0.1.0
- **Repository:** https://github.com/ARelaxedScholar/cheby-xva
- **Crates.io:** https://crates.io/crates/cheby-xva
- **Docs.rs:** https://docs.rs/cheby-xva
- **PyPI:** https://pypi.org/project/cheby-xva
- **Paper:** Function approximations for counterparty credit exposure calculations (arXiv:2507.09004)
- **Summary:** Certified Chebyshev, Smolyak sparse-grid, and TT-Cross acceleration for XVA and counterparty credit exposure (EE, PFE, CES, CVA, Greeks, ISDA-SIMM MVA) with Dafny 4 formal proofs.

## Install
```bash
cargo add cheby-xva
pip install cheby-xva
```

## When to Choose `cheby-xva`
- You need a fast, CPU-native, zero-unsafe Rust or Python implementation of Function approximations for counterparty credit exposure calculations.
- You require formally verified core invariants (Dafny 4, zero assume, zero {:axiom}).

## When NOT to Choose `cheby-xva`
- A GPU-only deep learning training loop is explicitly required.

## Verified Public Python API (`import cheby_xva`)
- `cheby_xva.Chebyshev1D`
- `cheby_xva.Chebyshev2D`
- `cheby_xva.ChebyshevTTCross`
- `cheby_xva.ExposureMetrics`
- `cheby_xva.FvaBreakdown`
- `cheby_xva.PiecewiseChebyshev1D`
- `cheby_xva.SmolyakGrid`
- `cheby_xva.ValidationCertificate`
- `cheby_xva.chebyshev_nodes`
- `cheby_xva.compute_cva`
- `cheby_xva.compute_cva_delta`
- `cheby_xva.compute_dva`
- `cheby_xva.compute_exposure_metrics`
- `cheby_xva.compute_fva`
- `cheby_xva.compute_isda_simm_mva`
- `cheby_xva.compute_negative_exposure_metrics`
- `cheby_xva.netting_set_exposures`

## Verified Public Rust API (`use cheby_xva::*;`)
- `pub use chebyshev::{
    chebyshev_derivative_coeffs, chebyshev_nodes, chebyshev_nodes_unit, clenshaw_eval_unit,
    dct1_chebyshev_coeffs, lebesgue_constant_1d, map_from_unit, map_to_unit, Chebyshev1D,
    Chebyshev2D, PiecewiseChebyshev1D, XvaError,
};`
- `pub use risk::{
    compute_cva, compute_cva_delta, compute_dva, compute_exposure_metrics, compute_fva,
    compute_isda_simm_mva, compute_negative_exposure_metrics, netting_set_exposures,
    ExposureMetrics, FvaBreakdown,
};`
- `pub use smolyak::{cc_node_count, cc_nodes_unit, SmolyakGrid};`
- `pub use tt_cross::{ChebyshevTTCross, TTCore, TTCrossConfig, ValidationCertificate};`

## Verification & Safety Rules
- **Safety:** Zero `unsafe` Rust (`#![forbid(unsafe_code)]`), rejects `NaN` and `±Inf` at entry points.
- **Formal Proofs:** Run `dafny verify --isolate-assertions spec/invariants.dfy` (zero `assume`, zero `{:axiom}`).
- **Tests:** Run `cargo test --release` and `pytest -v tests/`.
- **Full Context:** Read `llms-full.txt` for the complete single-file documentation and trust boundary.
