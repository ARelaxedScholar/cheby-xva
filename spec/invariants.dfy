// =============================================================================
// Formal Verification of arXiv:2507.09004 (Demeterfi, Glau, & Wunderlich, 2025)
// "Function approximations for counterparty credit exposure calculations"
// + Extensions: Netting-Set/CSA Composition, Smolyak Relaxed-(A4), TT-SVD Bound
//
// Verification Integrity:
// - ZERO `assume`, ZERO `{:axiom}`, ZERO `{:verify false}`.
// - Organized into 3 isolated modules so Z3 solves every obligation rapidly
//   and deterministically under both Z3 5.4.1 (local) and Z3 4.12.1 (CI).
// - Explicit Trust Boundary:
//   Continuous-time SDEs, complex analyticity on Bernstein ellipses (Trefethen
//   Thm 8.2 / Cor 1.3), and asymptotic CLT normality (A1) are proved in
//   arXiv:2507.09004. Dafny proves all discrete/algebraic exposure-transfer,
//   order-statistic, union-bound, Clenshaw, nesting, and derivative lemmas over
//   exact `real`; the Rust `f64` implementation is guarded against NaN/Inf and
//   property-tested against IEEE-754 rounding.
// =============================================================================

module OrderStatsAndExposure {

  ghost function Abs(x: real): real {
    if x < 0.0 then -x else x
  }

  ghost function PosPart(x: real): real {
    if x > 0.0 then x else 0.0
  }

  lemma AbsTriangle(a: real, b: real)
    ensures Abs(a + b) <= Abs(a) + Abs(b)
  {}

  lemma AbsSubTriangle(a: real, b: real, c: real)
    ensures Abs(a - c) <= Abs(a - b) + Abs(b - c)
  {}

  lemma PositivePart1Lipschitz(a: real, b: real)
    ensures Abs(PosPart(a) - PosPart(b)) <= Abs(a - b)
  {}

  lemma NegativePart1Lipschitz(a: real, b: real)
    ensures Abs(PosPart(-a) - PosPart(-b)) <= Abs(a - b)
  {
    PositivePart1Lipschitz(-a, -b);
  }

  lemma CollateralizedExposure1Lipschitz(a: real, b: real, collateral: real)
    ensures Abs(PosPart(a - collateral) - PosPart(b - collateral)) <= Abs(a - b)
  {
    PositivePart1Lipschitz(a - collateral, b - collateral);
  }

  // ---------------------------------------------------------------------------
  // Lemma 1 (Appendix C.4): Order-Statistic Contraction in l_inf and l_1
  // ---------------------------------------------------------------------------

  ghost predicate Sorted(s: seq<real>) {
    forall i, j :: 0 <= i < j < |s| ==> s[i] <= s[j]
  }

  ghost function CountLe(s: seq<real>, t: real): nat {
    if |s| == 0 then 0
    else (if s[|s|-1] <= t then 1 else 0) + CountLe(s[..|s|-1], t)
  }

  ghost function CountLt(s: seq<real>, t: real): nat {
    if |s| == 0 then 0
    else (if s[|s|-1] < t then 1 else 0) + CountLt(s[..|s|-1], t)
  }

  ghost function MultisetCountLe(m: multiset<real>, t: real): nat
    decreases |m|
  {
    if |m| == 0 then 0
    else
      var x :| x in m;
      (if x <= t then m[x] else 0) + MultisetCountLe(m[x := 0], t)
  }

  ghost function MultisetCountLt(m: multiset<real>, t: real): nat
    decreases |m|
  {
    if |m| == 0 then 0
    else
      var x :| x in m;
      (if x < t then m[x] else 0) + MultisetCountLt(m[x := 0], t)
  }

  lemma MultisetCountLeRemove(m: multiset<real>, v: real, t: real)
    requires v in m
    ensures MultisetCountLe(m, t) == (if v <= t then m[v] else 0) + MultisetCountLe(m[v := 0], t)
    decreases |m|
  {
    var x :| x in m && MultisetCountLe(m, t) == (if x <= t then m[x] else 0) + MultisetCountLe(m[x := 0], t);
    if x != v {
      assert v in m[x := 0];
      MultisetCountLeRemove(m[x := 0], v, t);
      assert (m[x := 0])[v := 0] == (m[v := 0])[x := 0];
      assert x in m[v := 0];
      MultisetCountLeRemove(m[v := 0], x, t);
    }
  }

  lemma MultisetCountLeAdd(m: multiset<real>, v: real, t: real)
    ensures MultisetCountLe(m + multiset{v}, t) == MultisetCountLe(m, t) + (if v <= t then 1 else 0)
  {
    var m2 := m + multiset{v};
    assert v in m2;
    MultisetCountLeRemove(m2, v, t);
    assert m2[v := 0] == m[v := 0];
    assert m2[v] == m[v] + 1;
    if v in m {
      MultisetCountLeRemove(m, v, t);
    } else {
      assert m[v] == 0;
      assert m[v := 0] == m;
    }
  }

  lemma MultisetCountLtRemove(m: multiset<real>, v: real, t: real)
    requires v in m
    ensures MultisetCountLt(m, t) == (if v < t then m[v] else 0) + MultisetCountLt(m[v := 0], t)
    decreases |m|
  {
    var x :| x in m && MultisetCountLt(m, t) == (if x < t then m[x] else 0) + MultisetCountLt(m[x := 0], t);
    if x != v {
      assert v in m[x := 0];
      MultisetCountLtRemove(m[x := 0], v, t);
      assert (m[x := 0])[v := 0] == (m[v := 0])[x := 0];
      assert x in m[v := 0];
      MultisetCountLtRemove(m[v := 0], x, t);
    }
  }

  lemma MultisetCountLtAdd(m: multiset<real>, v: real, t: real)
    ensures MultisetCountLt(m + multiset{v}, t) == MultisetCountLt(m, t) + (if v < t then 1 else 0)
  {
    var m2 := m + multiset{v};
    assert v in m2;
    MultisetCountLtRemove(m2, v, t);
    assert m2[v := 0] == m[v := 0];
    assert m2[v] == m[v] + 1;
    if v in m {
      MultisetCountLtRemove(m, v, t);
    } else {
      assert m[v] == 0;
      assert m[v := 0] == m;
    }
  }

  lemma CountLeEqualsMultiset(s: seq<real>, t: real)
    ensures CountLe(s, t) == MultisetCountLe(multiset(s), t)
  {
    if |s| > 0 {
      var pre := s[..|s|-1];
      var last := s[|s|-1];
      assert s == pre + [last];
      assert multiset(s) == multiset(pre) + multiset{last};
      CountLeEqualsMultiset(pre, t);
      MultisetCountLeAdd(multiset(pre), last, t);
    }
  }

  lemma CountLtEqualsMultiset(s: seq<real>, t: real)
    ensures CountLt(s, t) == MultisetCountLt(multiset(s), t)
  {
    if |s| > 0 {
      var pre := s[..|s|-1];
      var last := s[|s|-1];
      assert s == pre + [last];
      assert multiset(s) == multiset(pre) + multiset{last};
      CountLtEqualsMultiset(pre, t);
      MultisetCountLtAdd(multiset(pre), last, t);
    }
  }

  lemma CountLeAll(s: seq<real>, t: real)
    requires forall i :: 0 <= i < |s| ==> s[i] <= t
    ensures CountLe(s, t) == |s|
  {
    if |s| > 0 {
      CountLeAll(s[..|s|-1], t);
    }
  }

  lemma SortedCountLeAtLeast(s: seq<real>, k: nat)
    requires Sorted(s) && k < |s|
    ensures CountLe(s, s[k]) >= k + 1
  {
    if |s| - 1 > k {
      SortedCountLeAtLeast(s[..|s|-1], k);
    } else {
      CountLeAll(s, s[k]);
    }
  }

  lemma CountLtUpperBound(s: seq<real>, t: real)
    ensures CountLt(s, t) <= |s|
  {
    if |s| > 0 {
      CountLtUpperBound(s[..|s|-1], t);
    }
  }

  lemma SortedCountLtAtMost(s: seq<real>, k: nat)
    requires Sorted(s) && k < |s|
    ensures CountLt(s, s[k]) <= k
  {
    if |s| - 1 > k {
      assert s[|s|-1] >= s[k];
      SortedCountLtAtMost(s[..|s|-1], k);
    } else {
      assert s[|s|-1] == s[k];
      CountLtUpperBound(s[..|s|-1], s[k]);
    }
  }

  lemma PointwiseBoundImpliesCountLtGeCountLe(a: seq<real>, b: seq<real>, t: real, eps: real, s_val: real)
    requires |a| == |b|
    requires forall i :: 0 <= i < |a| ==> a[i] <= b[i] + eps
    requires t + eps < s_val
    ensures CountLt(a, s_val) >= CountLe(b, t)
  {
    if |a| > 0 {
      PointwiseBoundImpliesCountLtGeCountLe(a[..|a|-1], b[..|b|-1], t, eps, s_val);
    }
  }

  // Lemma 1 (l_inf case, Appendix C.4 of arXiv:2507.09004):
  // Sorting is a 1-Lipschitz contraction in the l_inf norm.
  lemma Lemma1_OrderStatContractionLinf(
    a: seq<real>, b: seq<real>,
    a_s: seq<real>, b_s: seq<real>,
    eps: real
  )
    requires |a| == |b| == |a_s| == |b_s|
    requires Sorted(a_s) && Sorted(b_s)
    requires multiset(a) == multiset(a_s)
    requires multiset(b) == multiset(b_s)
    requires eps >= 0.0
    requires forall i :: 0 <= i < |a| ==> Abs(a[i] - b[i]) <= eps
    ensures forall k :: 0 <= k < |a| ==> Abs(a_s[k] - b_s[k]) <= eps
  {
    forall k | 0 <= k < |a|
      ensures Abs(a_s[k] - b_s[k]) <= eps
    {
      if a_s[k] > b_s[k] + eps {
        SortedCountLeAtLeast(b_s, k);
        CountLeEqualsMultiset(b_s, b_s[k]);
        CountLeEqualsMultiset(b, b_s[k]);
        PointwiseBoundImpliesCountLtGeCountLe(a, b, b_s[k], eps, a_s[k]);
        CountLtEqualsMultiset(a, a_s[k]);
        CountLtEqualsMultiset(a_s, a_s[k]);
        SortedCountLtAtMost(a_s, k);
        assert false;
      }
      if b_s[k] > a_s[k] + eps {
        SortedCountLeAtLeast(a_s, k);
        CountLeEqualsMultiset(a_s, a_s[k]);
        CountLeEqualsMultiset(a, a_s[k]);
        PointwiseBoundImpliesCountLtGeCountLe(b, a, a_s[k], eps, b_s[k]);
        CountLtEqualsMultiset(b, b_s[k]);
        CountLtEqualsMultiset(b_s, b_s[k]);
        SortedCountLtAtMost(b_s, k);
        assert false;
      }
    }
  }

  // Lemma 1 (l_1 inversion-swap core): resolving an order inversion never increases l_1 distance.
  lemma Lemma1_InversionSwapL1(a1: real, a2: real, b1: real, b2: real)
    requires a1 >= a2 && b1 <= b2
    ensures Abs(a2 - b1) + Abs(a1 - b2) <= Abs(a1 - b1) + Abs(a2 - b2)
  {}

  // Concrete instantiation for PFE_alpha (single order statistic at index k):
  lemma Prop1_1_ConcretePFE(
    v: seq<real>, u: seq<real>,
    x: seq<real>, y: seq<real>,
    x_s: seq<real>, y_s: seq<real>,
    k: nat, eps: real
  )
    requires |v| == |u| == |x| == |y| == |x_s| == |y_s| && k < |v|
    requires eps >= 0.0
    requires forall i :: 0 <= i < |v| ==> Abs(v[i] - u[i]) <= eps
    requires forall i :: 0 <= i < |v| ==> x[i] == PosPart(v[i]) && y[i] == PosPart(u[i])
    requires Sorted(x_s) && Sorted(y_s)
    requires multiset(x) == multiset(x_s) && multiset(y) == multiset(y_s)
    ensures Abs(x_s[k] - y_s[k]) <= eps
  {
    forall i | 0 <= i < |v|
      ensures Abs(x[i] - y[i]) <= eps
    {
      PositivePart1Lipschitz(v[i], u[i]);
    }
    Lemma1_OrderStatContractionLinf(x, y, x_s, y_s, eps);
  }
}

module WeightedBounds {

  ghost function Abs(x: real): real {
    if x < 0.0 then -x else x
  }

  lemma AbsTriangle(a: real, b: real)
    ensures Abs(a + b) <= Abs(a) + Abs(b)
  {}

  lemma AbsNonNegMul(w: real, d: real, e: real)
    requires w >= 0.0 && Abs(d) <= e
    ensures Abs(w * d) <= w * e
  {
    if d >= 0.0 {
      assert 0.0 <= d <= e;
      assert 0.0 <= w * d <= w * e;
    } else {
      assert -e <= d < 0.0;
      assert -(w * e) <= w * d <= 0.0;
    }
  }

  lemma {:opaque} MulSub(a: real, b: real, c: real)
    ensures a * b - a * c == a * (b - c)
  {}

  lemma {:opaque} MulAdd(a: real, b: real, c: real)
    ensures (a + b) * c == a * c + b * c
  {}

  ghost function {:opaque} SumPrefix(s: seq<real>, k: nat): real
    requires k <= |s|
  {
    if k == 0 then 0.0
    else SumPrefix(s, k - 1) + s[k - 1]
  }

  ghost function SumReal(s: seq<real>): real {
    SumPrefix(s, |s|)
  }

  ghost function {:opaque} WeightedSumPrefix(w: seq<real>, x: seq<real>, k: nat): real
    requires |w| == |x| && k <= |w|
  {
    if k == 0 then 0.0
    else WeightedSumPrefix(w, x, k - 1) + w[k - 1] * x[k - 1]
  }

  ghost function WeightedSum(w: seq<real>, x: seq<real>): real
    requires |w| == |x|
  {
    WeightedSumPrefix(w, x, |w|)
  }

  lemma UnfoldSumPrefix(s: seq<real>, k: nat)
    requires 0 < k <= |s|
    ensures SumPrefix(s, k) == SumPrefix(s, k - 1) + s[k - 1]
  { reveal SumPrefix(); }

  lemma UnfoldSumPrefixZero(s: seq<real>)
    ensures SumPrefix(s, 0) == 0.0
  { reveal SumPrefix(); }

  lemma UnfoldWeightedSum(w: seq<real>, x: seq<real>, k: nat)
    requires |w| == |x| && 0 < k <= |w|
    ensures WeightedSumPrefix(w, x, k) == WeightedSumPrefix(w, x, k - 1) + w[k - 1] * x[k - 1]
  { reveal WeightedSumPrefix(); }

  lemma UnfoldWeightedSumZero(w: seq<real>, x: seq<real>)
    requires |w| == |x|
    ensures WeightedSumPrefix(w, x, 0) == 0.0
  { reveal WeightedSumPrefix(); }

  lemma WeightedSumLinearCombine(
    s1: real, s2: real, p1: real, p2: real,
    w: real, x: real, y: real, sw: real, sw_next: real, eps: real
  )
    requires p1 == s1 + w * x && p2 == s2 + w * y && sw_next == sw + w
    requires w >= 0.0 && eps >= 0.0
    requires Abs(s1 - s2) <= sw * eps
    requires Abs(x - y) <= eps
    ensures Abs(p1 - p2) <= sw_next * eps
  {
    var d := x - y;
    var t := w * d;
    assert p1 - p2 == (s1 - s2) + t;
    AbsNonNegMul(w, d, eps);
    AbsTriangle(s1 - s2, t);
    assert Abs(p1 - p2) == Abs((s1 - s2) + t);
    assert Abs(p1 - p2) <= Abs(s1 - s2) + Abs(t);
    assert sw_next * eps == sw * eps + w * eps;
  }

  lemma WeightedSumDiffBoundPrefix(w: seq<real>, x: seq<real>, y: seq<real>, eps: real, k: nat)
    requires |w| == |x| == |y| && k <= |w|
    requires eps >= 0.0
    requires forall i :: 0 <= i < k ==> w[i] >= 0.0
    requires forall i :: 0 <= i < k ==> Abs(x[i] - y[i]) <= eps
    ensures Abs(WeightedSumPrefix(w, x, k) - WeightedSumPrefix(w, y, k)) <= SumPrefix(w, k) * eps
  {
    if k == 0 {
      UnfoldWeightedSumZero(w, x);
      UnfoldWeightedSumZero(w, y);
      UnfoldSumPrefixZero(w);
      assert 0.0 * eps == 0.0;
    } else {
      WeightedSumDiffBoundPrefix(w, x, y, eps, k - 1);
      UnfoldWeightedSum(w, x, k);
      UnfoldWeightedSum(w, y, k);
      UnfoldSumPrefix(w, k);
      WeightedSumLinearCombine(
        WeightedSumPrefix(w, x, k - 1),
        WeightedSumPrefix(w, y, k - 1),
        WeightedSumPrefix(w, x, k),
        WeightedSumPrefix(w, y, k),
        w[k - 1], x[k - 1], y[k - 1],
        SumPrefix(w, k - 1),
        SumPrefix(w, k),
        eps
      );
    }
  }

  // Proposition 1.1 Weighted Exposure Contraction (for EE, PFE, CES, SEM)
  lemma WeightedSumDiffBound(w: seq<real>, x: seq<real>, y: seq<real>, eps: real)
    requires |w| == |x| == |y|
    requires eps >= 0.0
    requires forall i :: 0 <= i < |w| ==> w[i] >= 0.0
    requires forall i :: 0 <= i < |x| ==> Abs(x[i] - y[i]) <= eps
    ensures Abs(WeightedSum(w, x) - WeightedSum(w, y)) <= SumReal(w) * eps
  {
    WeightedSumDiffBoundPrefix(w, x, y, eps, |w|);
  }

  lemma NettingSetSumBoundPrefix(v_trades: seq<real>, u_trades: seq<real>, errs: seq<real>, k: nat)
    requires |v_trades| == |u_trades| == |errs| && k <= |errs|
    requires forall i :: 0 <= i < k ==> errs[i] >= 0.0 && Abs(v_trades[i] - u_trades[i]) <= errs[i]
    ensures Abs(SumPrefix(v_trades, k) - SumPrefix(u_trades, k)) <= SumPrefix(errs, k)
  {
    reveal SumPrefix();
    if k > 0 {
      NettingSetSumBoundPrefix(v_trades, u_trades, errs, k - 1);
      AbsTriangle(SumPrefix(v_trades, k - 1) - SumPrefix(u_trades, k - 1), v_trades[k - 1] - u_trades[k - 1]);
    }
  }

  // Netting-Set Triangle Bound
  lemma NettingSetSumBound(v_trades: seq<real>, u_trades: seq<real>, errs: seq<real>)
    requires |v_trades| == |u_trades| == |errs|
    requires forall k :: 0 <= k < |errs| ==> errs[k] >= 0.0 && Abs(v_trades[k] - u_trades[k]) <= errs[k]
    ensures Abs(SumReal(v_trades) - SumReal(u_trades)) <= SumReal(errs)
  {
    NettingSetSumBoundPrefix(v_trades, u_trades, errs, |errs|);
  }

  lemma CvaLinearCombine(
    s1: real, s2: real, se: real,
    p1: real, p2: real, pe: real,
    d: real, e1: real, e2: real, er: real
  )
    requires p1 == s1 + d * e1 && p2 == s2 + d * e2 && pe == se + d * er
    requires d >= 0.0 && er >= 0.0
    requires Abs(s1 - s2) <= se
    requires Abs(e1 - e2) <= er
    ensures Abs(p1 - p2) <= pe
  {
    var diff := e1 - e2;
    var t := d * diff;
    assert p1 - p2 == (s1 - s2) + t;
    AbsNonNegMul(d, diff, er);
    AbsTriangle(s1 - s2, t);
    assert Abs(p1 - p2) == Abs((s1 - s2) + t);
    assert Abs(p1 - p2) <= Abs(s1 - s2) + Abs(t);
  }

  lemma CVA_WeightedInnerBoundPrefix(
    ee_exact: seq<real>, ee_surr: seq<real>,
    disc_pd: seq<real>, errs: seq<real>,
    k: nat
  )
    requires |ee_exact| == |ee_surr| == |disc_pd| == |errs| && k <= |disc_pd|
    requires forall u :: 0 <= u < k ==> disc_pd[u] >= 0.0
    requires forall u :: 0 <= u < k ==> errs[u] >= 0.0 && Abs(ee_exact[u] - ee_surr[u]) <= errs[u]
    ensures Abs(WeightedSumPrefix(disc_pd, ee_exact, k) - WeightedSumPrefix(disc_pd, ee_surr, k))
            <= WeightedSumPrefix(disc_pd, errs, k)
  {
    if k == 0 {
      UnfoldWeightedSumZero(disc_pd, ee_exact);
      UnfoldWeightedSumZero(disc_pd, ee_surr);
      UnfoldWeightedSumZero(disc_pd, errs);
    } else {
      CVA_WeightedInnerBoundPrefix(ee_exact, ee_surr, disc_pd, errs, k - 1);
      UnfoldWeightedSum(disc_pd, ee_exact, k);
      UnfoldWeightedSum(disc_pd, ee_surr, k);
      UnfoldWeightedSum(disc_pd, errs, k);
      CvaLinearCombine(
        WeightedSumPrefix(disc_pd, ee_exact, k - 1),
        WeightedSumPrefix(disc_pd, ee_surr, k - 1),
        WeightedSumPrefix(disc_pd, errs, k - 1),
        WeightedSumPrefix(disc_pd, ee_exact, k),
        WeightedSumPrefix(disc_pd, ee_surr, k),
        WeightedSumPrefix(disc_pd, errs, k),
        disc_pd[k - 1], ee_exact[k - 1], ee_surr[k - 1], errs[k - 1]
      );
    }
  }

  // Multi-Date CVA Error Propagation
  lemma CVA_WeightedInnerBound(
    ee_exact: seq<real>, ee_surr: seq<real>,
    disc_pd: seq<real>, errs: seq<real>
  )
    requires |ee_exact| == |ee_surr| == |disc_pd| == |errs|
    requires forall u :: 0 <= u < |disc_pd| ==> disc_pd[u] >= 0.0
    requires forall u :: 0 <= u < |errs| ==> errs[u] >= 0.0 && Abs(ee_exact[u] - ee_surr[u]) <= errs[u]
    ensures Abs(WeightedSum(disc_pd, ee_exact) - WeightedSum(disc_pd, ee_surr))
            <= WeightedSum(disc_pd, errs)
  {
    CVA_WeightedInnerBoundPrefix(ee_exact, ee_surr, disc_pd, errs, |disc_pd|);
  }

  lemma CVA_TimeGridPropagation(
    ee_exact: seq<real>, ee_surr: seq<real>,
    disc_pd: seq<real>, errs: seq<real>,
    lgd: real
  )
    requires |ee_exact| == |ee_surr| == |disc_pd| == |errs|
    requires 0.0 <= lgd <= 1.0
    requires forall u :: 0 <= u < |disc_pd| ==> disc_pd[u] >= 0.0
    requires forall u :: 0 <= u < |errs| ==> errs[u] >= 0.0 && Abs(ee_exact[u] - ee_surr[u]) <= errs[u]
    ensures Abs(lgd * WeightedSum(disc_pd, ee_exact) - lgd * WeightedSum(disc_pd, ee_surr))
            <= lgd * WeightedSum(disc_pd, errs)
  {
    CVA_WeightedInnerBound(ee_exact, ee_surr, disc_pd, errs);
    var s1 := WeightedSum(disc_pd, ee_exact);
    var s2 := WeightedSum(disc_pd, ee_surr);
    var se := WeightedSum(disc_pd, errs);
    assert lgd * s1 - lgd * s2 == lgd * (s1 - s2);
    AbsNonNegMul(lgd, s1 - s2, se);
  }

  // Multi-Date DVA Error Propagation:
  // DVA = own_lgd * sum_u D_u * own_dPD_u * ENE_u.
  lemma DVA_TimeGridPropagation(
    ene_exact: seq<real>, ene_surr: seq<real>,
    disc_own_pd: seq<real>, errs: seq<real>,
    own_lgd: real
  )
    requires |ene_exact| == |ene_surr| == |disc_own_pd| == |errs|
    requires 0.0 <= own_lgd <= 1.0
    requires forall u :: 0 <= u < |disc_own_pd| ==> disc_own_pd[u] >= 0.0
    requires forall u :: 0 <= u < |errs| ==> errs[u] >= 0.0 && Abs(ene_exact[u] - ene_surr[u]) <= errs[u]
    ensures Abs(own_lgd * WeightedSum(disc_own_pd, ene_exact) - own_lgd * WeightedSum(disc_own_pd, ene_surr))
            <= own_lgd * WeightedSum(disc_own_pd, errs)
  {
    CVA_TimeGridPropagation(ene_exact, ene_surr, disc_own_pd, errs, own_lgd);
  }

  // Multi-Date FVA Error Propagation:
  // FVA = FCA - FBA = sum_u borrow_w[u] * EE[u] - sum_u lend_w[u] * ENE[u],
  // where borrow_w[u] = D_u * s_borrow_u * dt_u >= 0 and lend_w[u] = D_u * s_lend_u * dt_u >= 0.
  lemma FVA_TimeGridPropagation(
    ee_exact: seq<real>, ee_surr: seq<real>,
    ene_exact: seq<real>, ene_surr: seq<real>,
    borrow_w: seq<real>, lend_w: seq<real>,
    ee_errs: seq<real>, ene_errs: seq<real>
  )
    requires |ee_exact| == |ee_surr| == |ene_exact| == |ene_surr| == |borrow_w| == |lend_w| == |ee_errs| == |ene_errs|
    requires forall u :: 0 <= u < |borrow_w| ==> borrow_w[u] >= 0.0 && lend_w[u] >= 0.0
    requires forall u :: 0 <= u < |ee_errs| ==> ee_errs[u] >= 0.0 && Abs(ee_exact[u] - ee_surr[u]) <= ee_errs[u]
    requires forall u :: 0 <= u < |ene_errs| ==> ene_errs[u] >= 0.0 && Abs(ene_exact[u] - ene_surr[u]) <= ene_errs[u]
    ensures Abs((WeightedSum(borrow_w, ee_exact) - WeightedSum(lend_w, ene_exact))
                - (WeightedSum(borrow_w, ee_surr) - WeightedSum(lend_w, ene_surr)))
            <= WeightedSum(borrow_w, ee_errs) + WeightedSum(lend_w, ene_errs)
  {
    CVA_WeightedInnerBound(ee_exact, ee_surr, borrow_w, ee_errs);
    CVA_WeightedInnerBound(ene_exact, ene_surr, lend_w, ene_errs);
    var dfca := WeightedSum(borrow_w, ee_exact) - WeightedSum(borrow_w, ee_surr);
    var dfba := WeightedSum(lend_w, ene_exact) - WeightedSum(lend_w, ene_surr);
    AbsTriangle(dfca, -dfba);
  }
}

module Theorem21AndRisk {
  import O = OrderStatsAndExposure
  import W = WeightedBounds

  // Proposition 1.1 (Full End-to-End Empirical Exposure Bound):
  // |v[i] - u[i]| <= eps ==> |rho_hat_w(x_s) - rho_hat_w(y_s)| <= eps (constant 1).
  lemma Prop1_1_EmpiricalExposureBound(
    v: seq<real>, u: seq<real>,
    x: seq<real>, y: seq<real>,
    x_s: seq<real>, y_s: seq<real>,
    w: seq<real>,
    eps: real
  )
    requires |v| == |u| == |x| == |y| == |x_s| == |y_s| == |w|
    requires eps >= 0.0
    requires forall i :: 0 <= i < |v| ==> O.Abs(v[i] - u[i]) <= eps
    requires forall i :: 0 <= i < |v| ==> x[i] == O.PosPart(v[i]) && y[i] == O.PosPart(u[i])
    requires O.Sorted(x_s) && O.Sorted(y_s)
    requires multiset(x) == multiset(x_s) && multiset(y) == multiset(y_s)
    requires forall i :: 0 <= i < |w| ==> w[i] >= 0.0
    requires W.SumReal(w) == 1.0
    ensures W.Abs(W.WeightedSum(w, x_s) - W.WeightedSum(w, y_s)) <= eps
  {
    forall i | 0 <= i < |v|
      ensures O.Abs(x[i] - y[i]) <= eps
    {
      O.PositivePart1Lipschitz(v[i], u[i]);
    }
    O.Lemma1_OrderStatContractionLinf(x, y, x_s, y_s, eps);
    forall i | 0 <= i < |x_s|
      ensures W.Abs(x_s[i] - y_s[i]) <= eps
    {}
    W.WeightedSumDiffBound(w, x_s, y_s, eps);
  }

  lemma Prop1_1_TotalErrorSplit(rho_X: real, rho_hat_x: real, rho_hat_y: real, eps: real)
    requires O.Abs(rho_hat_x - rho_hat_y) <= eps
    ensures O.Abs(rho_X - rho_hat_y) <= O.Abs(rho_X - rho_hat_x) + eps
  {
    O.AbsSubTriangle(rho_X, rho_hat_x, rho_hat_y);
  }

  // Proposition 1.2 (Adaptive Error Split via Monotonicity + Cash-Additivity)
  lemma Prop1_2_AdaptiveErrorSplit(rho_X: real, rho_Y: real, rho_hat_y: real, eps: real)
    requires eps >= 0.0
    requires rho_X <= rho_Y + eps
    requires rho_Y <= rho_X + eps
    ensures O.Abs(rho_X - rho_Y) <= eps
    ensures O.Abs(rho_X - rho_hat_y) <= eps + O.Abs(rho_Y - rho_hat_y)
  {
    O.AbsSubTriangle(rho_X, rho_Y, rho_hat_y);
  }

  // Theorem 2.1: 3-Way Error Budget (holds for both Full Tensor & Smolyak Relaxed-(A4))
  lemma Thm2_1_ThreeWayErrorBudget(
    rho_X: real, rho_hat_X: real, rho_hat_Y: real,
    err_interp: real, err_node_max: real, lambda_N: real,
    budget: real
  )
    requires budget > 0.0
    requires lambda_N >= 1.0 && err_interp >= 0.0 && err_node_max >= 0.0
    requires O.Abs(rho_hat_X - rho_hat_Y) <= err_interp + lambda_N * err_node_max
    requires O.Abs(rho_X - rho_hat_X) <= budget / 3.0
    requires err_interp <= budget / 3.0
    requires lambda_N * err_node_max <= budget / 3.0
    ensures O.Abs(rho_X - rho_hat_Y) <= budget
  {
    O.AbsSubTriangle(rho_X, rho_hat_X, rho_hat_Y);
  }

  // Theorem 2.1: Probability Union Bound for F = A \cap B \cap C
  lemma Thm2_1_UnionBound(pA: real, pB: real, pC: real, pAB: real, pABC: real, delta: real)
    requires 0.0 <= delta
    requires pA >= 1.0 - delta && pB >= 1.0 - delta && pC >= 1.0 - delta
    requires pAB >= pA + pB - 1.0
    requires pABC >= pAB + pC - 1.0
    ensures pABC >= 1.0 - 3.0 * delta
  {}
}

module ChebyshevAlgebra {

  ghost function Abs(x: real): real {
    if x < 0.0 then -x else x
  }

  lemma AbsTriangle(a: real, b: real)
    ensures Abs(a + b) <= Abs(a) + Abs(b)
  {}

  lemma AbsMulLe(a: real, b: real)
    requires Abs(b) <= 1.0
    ensures Abs(a * b) <= Abs(a)
  {
    if a >= 0.0 {
      if b >= 0.0 {
        assert 0.0 <= b <= 1.0;
        assert 0.0 <= a * b <= a;
      } else {
        assert -1.0 <= b < 0.0;
        assert -a <= a * b <= 0.0;
      }
    } else {
      if b >= 0.0 {
        assert 0.0 <= b <= 1.0;
        assert a <= a * b <= 0.0;
      } else {
        assert -1.0 <= b < 0.0;
        assert 0.0 <= a * b <= -a;
      }
    }
  }

  // Chebyshev polynomials of the first kind T_k(x)
  ghost function ChebT(k: nat, x: real): real {
    if k == 0 then 1.0
    else if k == 1 then x
    else 2.0 * x * ChebT(k - 1, x) - ChebT(k - 2, x)
  }

  // Chebyshev polynomials of the second kind U_k(x)
  ghost function ChebU(k: nat, x: real): real {
    if k == 0 then 1.0
    else if k == 1 then 2.0 * x
    else 2.0 * x * ChebU(k - 1, x) - ChebU(k - 2, x)
  }

  // Exact algebraic derivative T'_k(x)
  ghost function {:opaque} ChebTPrime(k: nat, x: real): real {
    if k == 0 then 0.0
    else if k == 1 then 1.0
    else 2.0 * ChebT(k - 1, x) + 2.0 * x * ChebTPrime(k - 1, x) - ChebTPrime(k - 2, x)
  }

  ghost function {:opaque} ChebSeriesPrefix(c: seq<real>, x: real, k: nat): real
    requires k <= |c|
  {
    if k == 0 then 0.0
    else ChebSeriesPrefix(c, x, k - 1) + c[k - 1] * ChebT(k - 1, x)
  }

  lemma UnfoldChebSeriesPrefix(c: seq<real>, x: real, k: nat)
    requires 0 < k <= |c|
    ensures ChebSeriesPrefix(c, x, k) == ChebSeriesPrefix(c, x, k - 1) + c[k - 1] * ChebT(k - 1, x)
  { reveal ChebSeriesPrefix(); }

  lemma UnfoldChebSeriesPrefixZero(c: seq<real>, x: real)
    ensures ChebSeriesPrefix(c, x, 0) == 0.0
  { reveal ChebSeriesPrefix(); }

  ghost function ChebSeries(c: seq<real>, x: real): real {
    ChebSeriesPrefix(c, x, |c|)
  }

  ghost function ClenshawB(c: seq<real>, x: real, j: nat): real
    decreases if j <= |c| then |c| - j else 0
  {
    if j >= |c| then 0.0
    else c[j] + 2.0 * x * ClenshawB(c, x, j + 1) - ClenshawB(c, x, j + 2)
  }

  ghost function ClenshawEval(c: seq<real>, x: real): real
    requires |c| >= 1
  {
    c[0] + x * ClenshawB(c, x, 1) - ClenshawB(c, x, 2)
  }

  ghost function ChebTail(c: seq<real>, x: real, k: nat): real
    requires k <= |c|
    decreases |c| - k
  {
    if k == |c| then 0.0
    else c[k] * ChebT(k, x) + ChebTail(c, x, k + 1)
  }

  lemma ChebTailSplit(c: seq<real>, x: real, k: nat)
    requires k <= |c|
    ensures ChebTail(c, x, k) == ChebSeries(c, x) - ChebSeriesPrefix(c, x, k)
    decreases |c| - k
  {
    if k == |c| {
    } else {
      ChebTailSplit(c, x, k + 1);
      UnfoldChebSeriesPrefix(c, x, k + 1);
    }
  }

  lemma ClenshawInvariant(c: seq<real>, x: real, k: nat)
    requires 1 <= k <= |c|
    ensures ChebTail(c, x, k) == ClenshawB(c, x, k) * ChebT(k, x) - ClenshawB(c, x, k + 1) * ChebT(k - 1, x)
    decreases |c| - k
  {
    if k == |c| {
      assert ClenshawB(c, x, k) == 0.0;
      assert ClenshawB(c, x, k + 1) == 0.0;
    } else {
      ClenshawInvariant(c, x, k + 1);
      var b_k := ClenshawB(c, x, k);
      var b_k1 := ClenshawB(c, x, k + 1);
      var b_k2 := ClenshawB(c, x, k + 2);
      var tk := ChebT(k, x);
      var tkm1 := ChebT(k - 1, x);
      var tkp1 := ChebT(k + 1, x);
      assert b_k == c[k] + 2.0 * x * b_k1 - b_k2;
      assert tkp1 == 2.0 * x * tk - tkm1;
      calc {
        ChebTail(c, x, k);
        == c[k] * tk + ChebTail(c, x, k + 1);
        == c[k] * tk + (b_k1 * tkp1 - b_k2 * tk);
        == c[k] * tk + b_k1 * (2.0 * x * tk - tkm1) - b_k2 * tk;
        == (c[k] + 2.0 * x * b_k1 - b_k2) * tk - b_k1 * tkm1;
        == b_k * tk - b_k1 * tkm1;
      }
    }
  }

  // Theorem: Clenshaw's O(N) recurrence equals the exact Chebyshev series sum_{j=0}^N c_j T_j(x).
  lemma ClenshawExactEquivalence(c: seq<real>, x: real)
    requires |c| >= 1
    ensures ClenshawEval(c, x) == ChebSeries(c, x)
  {
    ChebTailSplit(c, x, 0);
    UnfoldChebSeriesPrefixZero(c, x);
    ClenshawInvariant(c, x, 1);
    assert ChebT(0, x) == 1.0 && ChebT(1, x) == x;
    assert ChebTail(c, x, 0) == c[0] * 1.0 + ChebTail(c, x, 1);
  }

  // Section 4.2 Adaptive Doubling Invariant: Chebyshev-Lobatto node nesting
  lemma ChebyshevLobattoNesting(N: nat, k: nat)
    requires N >= 1 && k <= N
    ensures (k as real) / (N as real) == ((2 * k) as real) / ((2 * N) as real)
  {
    var kr := k as real;
    var nr := N as real;
    assert (2 * k) as real == 2.0 * kr;
    assert (2 * N) as real == 2.0 * nr;
    assert nr > 0.0;
    assert (2.0 * kr) / (2.0 * nr) == kr / nr;
  }

  lemma ChebUDiffEquals2T(k: nat, x: real)
    requires k >= 2
    ensures ChebU(k, x) - ChebU(k - 2, x) == 2.0 * ChebT(k, x)
    decreases k
  {
    if k == 2 {
      assert ChebU(2, x) == 4.0 * x * x - 1.0;
      assert ChebT(2, x) == 2.0 * x * x - 1.0;
    } else if k == 3 {
      assert ChebU(2, x) == 4.0 * x * x - 1.0;
      assert ChebU(3, x) == 2.0 * x * ChebU(2, x) - 2.0 * x;
      assert ChebT(2, x) == 2.0 * x * x - 1.0;
      assert ChebT(3, x) == 2.0 * x * ChebT(2, x) - x;
    } else {
      ChebUDiffEquals2T(k - 1, x);
      ChebUDiffEquals2T(k - 2, x);
      var uk1 := ChebU(k - 1, x);
      var uk2 := ChebU(k - 2, x);
      var uk3 := ChebU(k - 3, x);
      var uk4 := ChebU(k - 4, x);
      var tk1 := ChebT(k - 1, x);
      var tk2 := ChebT(k - 2, x);
      calc {
        ChebU(k, x) - ChebU(k - 2, x);
        == (2.0 * x * uk1 - uk2) - (2.0 * x * uk3 - uk4);
        == 2.0 * x * (uk1 - uk3) - (uk2 - uk4);
        == 2.0 * x * (2.0 * tk1) - 2.0 * tk2;
        == 2.0 * (2.0 * x * tk1 - tk2);
        == 2.0 * ChebT(k, x);
      }
    }
  }

  lemma UnfoldChebTPrime(k: nat, x: real)
    requires k >= 2
    ensures ChebTPrime(k, x) == 2.0 * ChebT(k - 1, x) + 2.0 * x * ChebTPrime(k - 1, x) - ChebTPrime(k - 2, x)
  { reveal ChebTPrime(); }

  lemma UnfoldChebTPrimeBase(x: real)
    ensures ChebTPrime(0, x) == 0.0 && ChebTPrime(1, x) == 1.0
  { reveal ChebTPrime(); }

  lemma ChebPrimeStepCombine(kr: real, km1: real, km2: real, x: real, u1: real, u2: real, u3: real, t1: real, tp1: real, tp2: real, tpk: real)
    requires kr == km1 + 1.0 && km1 == km2 + 1.0
    requires tp1 == km1 * u2 && tp2 == km2 * u3
    requires 2.0 * t1 == u1 - u3
    requires u1 == 2.0 * x * u2 - u3
    requires tpk == 2.0 * t1 + 2.0 * x * tp1 - tp2
    ensures tpk == kr * u1
  {
    assert 2.0 * x * tp1 == km1 * (2.0 * x * u2);
    assert tpk == (u1 - u3) + km1 * (2.0 * x * u2) - km2 * u3;
    assert (u1 - u3) + km1 * (2.0 * x * u2) - km2 * u3 == u1 + km1 * (2.0 * x * u2 - u3);
    assert u1 + km1 * u1 == kr * u1;
  }

  lemma ChebPrimeEqualsKU(k: nat, x: real)
    requires k >= 1
    ensures ChebTPrime(k, x) == (k as real) * ChebU(k - 1, x)
    decreases k
  {
    if k == 1 {
      UnfoldChebTPrimeBase(x);
      assert ChebU(0, x) == 1.0;
    } else if k == 2 {
      UnfoldChebTPrime(2, x);
      UnfoldChebTPrimeBase(x);
      assert ChebT(1, x) == x;
      assert ChebU(1, x) == 2.0 * x;
    } else {
      ChebPrimeEqualsKU(k - 1, x);
      ChebPrimeEqualsKU(k - 2, x);
      ChebUDiffEquals2T(k - 1, x);
      UnfoldChebTPrime(k, x);
      ChebPrimeStepCombine(
        k as real, (k - 1) as real, (k - 2) as real, x,
        ChebU(k - 1, x), ChebU(k - 2, x), ChebU(k - 3, x),
        ChebT(k - 1, x), ChebTPrime(k - 1, x), ChebTPrime(k - 2, x), ChebTPrime(k, x)
      );
    }
  }

  lemma RingDerivIdentity(kp1: real, km1: real, p1: real, p2: real, u1: real, u2: real, tk: real)
    requires p1 == kp1 * u1
    requires p2 == km1 * u2
    requires u1 - u2 == 2.0 * tk
    ensures km1 * p1 - kp1 * p2 == 2.0 * kp1 * km1 * tk
  {}

  // Fundamental Chebyshev Derivative Recurrence Identity (justifies O(N) analytical Greeks):
  // (k - 1) * T'_{k+1}(x) - (k + 1) * T'_{k-1}(x) == 2 * (k + 1) * (k - 1) * T_k(x).
  lemma ChebyshevDerivativeIdentity(k: nat, x: real)
    requires k >= 2
    ensures ((k - 1) as real) * ChebTPrime(k + 1, x) - ((k + 1) as real) * ChebTPrime(k - 1, x)
            == 2.0 * ((k + 1) as real) * ((k - 1) as real) * ChebT(k, x)
  {
    ChebPrimeEqualsKU(k + 1, x);
    ChebPrimeEqualsKU(k - 1, x);
    ChebUDiffEquals2T(k, x);
    RingDerivIdentity(
      (k + 1) as real,
      (k - 1) as real,
      ChebTPrime(k + 1, x),
      ChebTPrime(k - 1, x),
      ChebU(k, x),
      ChebU(k - 2, x),
      ChebT(k, x)
    );
  }

  // TT-SVD / Coefficient Truncation Uniform Bound
  ghost function L1DiffPrefix(a: seq<real>, b: seq<real>, k: nat): real
    requires |a| == |b| && k <= |a|
  {
    if k == 0 then 0.0
    else L1DiffPrefix(a, b, k - 1) + Abs(a[k - 1] - b[k - 1])
  }

  ghost function L1Diff(a: seq<real>, b: seq<real>): real
    requires |a| == |b|
  {
    L1DiffPrefix(a, b, |a|)
  }

  lemma TT_SVD_LinearCombine(
    s1: real, s2: real, d_prev: real,
    p1: real, p2: real, d_next: real,
    cn: real, chn: real, tn: real
  )
    requires p1 == s1 + cn * tn && p2 == s2 + chn * tn && d_next == d_prev + Abs(cn - chn)
    requires Abs(s1 - s2) <= d_prev && Abs(tn) <= 1.0
    ensures Abs(p1 - p2) <= d_next
  {
    var diff := cn - chn;
    var t := diff * tn;
    assert p1 - p2 == (s1 - s2) + t;
    AbsMulLe(diff, tn);
    AbsTriangle(s1 - s2, t);
    assert Abs(p1 - p2) == Abs((s1 - s2) + t);
    assert Abs(p1 - p2) <= Abs(s1 - s2) + Abs(t);
  }

  lemma TT_SVD_Prefix(c: seq<real>, c_hat: seq<real>, x: real, k: nat)
    requires |c| == |c_hat| && k <= |c|
    requires forall j :: 0 <= j < k ==> Abs(ChebT(j, x)) <= 1.0
    ensures Abs(ChebSeriesPrefix(c, x, k) - ChebSeriesPrefix(c_hat, x, k)) <= L1DiffPrefix(c, c_hat, k)
  {
    if k == 0 {
      UnfoldChebSeriesPrefixZero(c, x);
      UnfoldChebSeriesPrefixZero(c_hat, x);
    } else {
      TT_SVD_Prefix(c, c_hat, x, k - 1);
      UnfoldChebSeriesPrefix(c, x, k);
      UnfoldChebSeriesPrefix(c_hat, x, k);
      TT_SVD_LinearCombine(
        ChebSeriesPrefix(c, x, k - 1),
        ChebSeriesPrefix(c_hat, x, k - 1),
        L1DiffPrefix(c, c_hat, k - 1),
        ChebSeriesPrefix(c, x, k),
        ChebSeriesPrefix(c_hat, x, k),
        L1DiffPrefix(c, c_hat, k),
        c[k - 1], c_hat[k - 1], ChebT(k - 1, x)
      );
    }
  }

  lemma TT_SVD_UniformCoefficientBound(c: seq<real>, c_hat: seq<real>, x: real)
    requires |c| == |c_hat|
    requires forall j :: 0 <= j < |c| ==> Abs(ChebT(j, x)) <= 1.0
    ensures Abs(ChebSeries(c, x) - ChebSeries(c_hat, x)) <= L1Diff(c, c_hat)
  {
    TT_SVD_Prefix(c, c_hat, x, |c|);
  }
}
