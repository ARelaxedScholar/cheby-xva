use criterion::{black_box, criterion_group, criterion_main, Criterion};
use cheby_xva::pricers::bs_call;
use cheby_xva::Chebyshev1D;

fn bench_chebyshev_eval(c: &mut Criterion) {
    let cheb = Chebyshev1D::from_fn(60.0, 140.0, 16, |s| bs_call(s, 100.0, 0.02, 0.2, 0.5)).unwrap();
    let xs: Vec<f64> = (0..10_000)
        .map(|i| 60.0 + 80.0 * (i as f64) / 10_000.0)
        .collect();

    c.bench_function("clenshaw_1d_deg16_10k_paths", |b| {
        b.iter(|| black_box(cheb.eval_batch(black_box(&xs))))
    });
}

criterion_group!(benches, bench_chebyshev_eval);
criterion_main!(benches);
