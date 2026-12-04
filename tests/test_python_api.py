import math
import cheby_xva


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(s: float, k: float = 100.0, r: float = 0.02, sigma: float = 0.2, tau: float = 0.5) -> float:
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * tau) / (sigma * math.sqrt(tau))
    d2 = d1 - sigma * math.sqrt(tau)
    return s * norm_cdf(d1) - k * math.exp(-r * tau) * norm_cdf(d2)


def bs_delta(s: float, k: float = 100.0, r: float = 0.02, sigma: float = 0.2, tau: float = 0.5) -> float:
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * tau) / (sigma * math.sqrt(tau))
    return norm_cdf(d1)


def test_chebyshev_1d_and_greeks_parity():
    c = cheby_xva.Chebyshev1D.fit(60.0, 140.0, 20, lambda s: bs_call(s))
    dc = c.derivative()
    for s in [70.0, 95.0, 100.0, 115.0, 135.0]:
        assert abs(c.eval(s) - bs_call(s)) < 1e-5
        assert abs(dc.eval(s) - bs_delta(s)) < 1e-4


def test_adaptive_nested_doubling():
    c, calls, est = cheby_xva.Chebyshev1D.adaptive_fit(60.0, 140.0, 1e-4, lambda s: bs_call(s))
    assert calls == c.degree + 1
    assert est < 1e-4
    assert abs(c.eval(102.5) - bs_call(102.5)) < 1e-4


def test_piecewise_strike_split():
    pw = cheby_xva.PiecewiseChebyshev1D.fit(
        70.0, 130.0, [100.0], 8, lambda s: bs_call(s, tau=0.02)
    )
    assert abs(pw.eval(100.5) - bs_call(100.5, tau=0.02)) < 0.05


def test_chebyshev_2d():
    c2 = cheby_xva.Chebyshev2D.fit(
        80.0, 120.0, 0.1, 0.4, 8, 6, lambda s, sig: bs_call(s, sigma=sig)
    )
    assert abs(c2.eval(105.0, 0.25) - bs_call(105.0, sigma=0.25)) < 1e-3
    dx = c2.partial_x()
    assert abs(dx.eval(105.0, 0.25) - bs_delta(105.0, sigma=0.25)) < 1e-2


def test_smolyak_3d():
    def basket(pt):
        g = math.exp(sum(math.log(x) for x in pt) / len(pt))
        return bs_call(g)

    sg = cheby_xva.SmolyakGrid.fit([(80.0, 120.0)] * 3, 3, basket)
    pt = [103.0, 97.0, 108.0]
    assert abs(sg.eval(pt) - basket(pt)) < 0.05


def test_tt_cross_4d_and_certificate():
    def basket(pt):
        g = math.exp(sum(math.log(x) for x in pt) / len(pt))
        return bs_call(g)

    tt = cheby_xva.ChebyshevTTCross.fit([(80.0, 120.0)] * 4, basket, degree=6, max_rank=4, oversample=2, sweeps=3)
    val_pts = [[85.0 + 30.0 * (((i * 31 + d * 17) % 89) / 89.0) for d in range(4)] for i in range(60)]
    cert = tt.certify(val_pts, basket, delta=0.05)
    assert cert.confidence > 0.95
    assert cert.max_err < 0.25


def test_exposure_cva_and_mva():
    spots = [70.0 + i * 0.6 for i in range(100)]
    vals = [bs_call(s) for s in spots]
    deltas = [bs_delta(s) for s in spots]
    m = cheby_xva.compute_exposure_metrics(vals, alpha=0.95)
    assert m.ee > 0.0 and m.pfe >= m.ee and m.ces >= m.pfe

    net = cheby_xva.netting_set_exposures([vals, [-0.5 * v for v in vals]], vm_threshold=5.0, mta=1.0)
    assert len(net) == 100

    cva = cheby_xva.compute_cva([m.ee, m.ee], [0.99, 0.98], [0.01, 0.01], lgd=0.6)
    assert cva > 0.0

    neg_vals = [v - 10.0 for v in vals]
    neg_m = cheby_xva.compute_negative_exposure_metrics(neg_vals, alpha=0.95)
    dva = cheby_xva.compute_dva([neg_m.ee, neg_m.ee], [0.99, 0.98], [0.01, 0.01], own_lgd=0.6)
    assert dva > 0.0

    fva = cheby_xva.compute_fva(
        [m.ee, m.ee], [neg_m.ee, neg_m.ee], [0.99, 0.98], [0.5, 0.5], [0.015, 0.015], [0.008, 0.008]
    )
    assert abs(fva.fva - (fva.fca - fva.fba)) < 1e-12

    cva_d = cheby_xva.compute_cva_delta([spots, spots], [deltas, deltas], 100.0, [0.99, 0.98], [0.01, 0.01], lgd=0.6)
    assert cva_d > 0.0

    shocks = [-2.0 + 0.04 * i for i in range(100)]
    mva = cheby_xva.compute_isda_simm_mva([deltas, deltas], shocks, [0.5, 0.5], [0.01, 0.01], alpha=0.99)
    assert mva > 0.0
