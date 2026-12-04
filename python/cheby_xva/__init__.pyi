from typing import Callable, Sequence, Tuple

class ExposureMetrics:
    ee: float
    pfe: float
    ces: float
    alpha: float
    n_paths: int

class FvaBreakdown:
    fca: float
    fba: float
    fva: float

class ValidationCertificate:
    k_val: int
    max_err: float
    mean_err: float
    delta: float
    confidence: float
    pricer_calls: int
    max_pivot_cond: float

class Chebyshev1D:
    @property
    def degree(self) -> int: ...
    @property
    def coeffs(self) -> list[float]: ...
    @staticmethod
    def from_node_values(a: float, b: float, values: Sequence[float]) -> Chebyshev1D: ...
    @staticmethod
    def fit(a: float, b: float, degree: int, pricer: Callable[[float], float]) -> Chebyshev1D: ...
    @staticmethod
    def adaptive_fit(
        a: float,
        b: float,
        target_tol: float,
        pricer: Callable[[float], float],
        max_degree: int = 64,
    ) -> Tuple[Chebyshev1D, int, float]: ...
    def eval(self, x: float) -> float: ...
    def eval_batch(self, xs: Sequence[float]) -> list[float]: ...
    def derivative(self) -> Chebyshev1D: ...

class PiecewiseChebyshev1D:
    @staticmethod
    def fit(
        a: float,
        b: float,
        breakpoints: Sequence[float],
        degree_per_piece: int,
        pricer: Callable[[float], float],
    ) -> PiecewiseChebyshev1D: ...
    def eval(self, x: float) -> float: ...
    def eval_batch(self, xs: Sequence[float]) -> list[float]: ...
    def derivative(self) -> PiecewiseChebyshev1D: ...

class Chebyshev2D:
    @staticmethod
    def fit(
        ax: float,
        bx: float,
        ay: float,
        by: float,
        nx: int,
        ny: int,
        pricer: Callable[[float, float], float],
    ) -> Chebyshev2D: ...
    def eval(self, x: float, y: float) -> float: ...
    def eval_batch(self, xs: Sequence[float], ys: Sequence[float]) -> list[float]: ...
    def partial_x(self) -> Chebyshev2D: ...
    def partial_y(self) -> Chebyshev2D: ...

class SmolyakGrid:
    @property
    def unique_pricer_calls(self) -> int: ...
    @staticmethod
    def fit(
        bounds: Sequence[Tuple[float, float]],
        accuracy: int,
        pricer: Callable[[list[float]], float],
    ) -> SmolyakGrid: ...
    def eval(self, x: Sequence[float]) -> float: ...
    def eval_batch(self, points: Sequence[Sequence[float]]) -> list[float]: ...

class ChebyshevTTCross:
    @property
    def pricer_calls(self) -> int: ...
    @property
    def max_pivot_cond(self) -> float: ...
    @staticmethod
    def fit(
        bounds: Sequence[Tuple[float, float]],
        pricer: Callable[[list[float]], float],
        degree: int = 8,
        max_rank: int = 6,
        oversample: int = 3,
        sweeps: int = 4,
        noise_floor: float = 1e-5,
        seed: int = 42,
    ) -> ChebyshevTTCross: ...
    def eval(self, x: Sequence[float]) -> float: ...
    def eval_batch(self, points: Sequence[Sequence[float]]) -> list[float]: ...
    def certify(
        self,
        val_points: Sequence[Sequence[float]],
        pricer: Callable[[list[float]], float],
        delta: float = 0.01,
    ) -> ValidationCertificate: ...

def chebyshev_nodes(a: float, b: float, degree: int) -> list[float]: ...
def compute_exposure_metrics(values: Sequence[float], alpha: float = 0.95) -> ExposureMetrics: ...
def compute_negative_exposure_metrics(values: Sequence[float], alpha: float = 0.95) -> ExposureMetrics: ...
def netting_set_exposures(
    trade_values: Sequence[Sequence[float]],
    vm_threshold: float = 0.0,
    mta: float = 0.0,
) -> list[float]: ...
def compute_cva(
    ee_profile: Sequence[float],
    discount_factors: Sequence[float],
    pd_increments: Sequence[float],
    lgd: float = 0.6,
) -> float: ...
def compute_dva(
    ene_profile: Sequence[float],
    discount_factors: Sequence[float],
    own_pd_increments: Sequence[float],
    own_lgd: float = 0.6,
) -> float: ...
def compute_fva(
    ee_profile: Sequence[float],
    ene_profile: Sequence[float],
    discount_factors: Sequence[float],
    dt_steps: Sequence[float],
    borrow_spreads: Sequence[float],
    lend_spreads: Sequence[float],
) -> FvaBreakdown: ...
def compute_cva_delta(
    spot_paths: Sequence[Sequence[float]],
    delta_paths: Sequence[Sequence[float]],
    s0: float,
    discount_factors: Sequence[float],
    pd_increments: Sequence[float],
    lgd: float = 0.6,
) -> float: ...
def compute_isda_simm_mva(
    delta_paths: Sequence[Sequence[float]],
    mpor_shocks: Sequence[float],
    dt_steps: Sequence[float],
    funding_spreads: Sequence[float],
    alpha: float = 0.99,
) -> float: ...
