//! Tiny 2→2→3 classifier; finite-difference and extreme-logit tests.
type Params = [f64; 15];

fn softmax_loss(z: [f64; 3], target: usize) -> (f64, [f64; 3]) {
    let m = z.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let shifted = z.map(|v| v - m);
    let terms = shifted.map(f64::exp);
    let total: f64 = terms.iter().sum();
    (
        total.ln() - shifted[target],
        std::array::from_fn(|k| terms[k] / total - f64::from(k == target)),
    )
}

fn forward(p: &Params, x: [f64; 2]) -> ([f64; 2], [f64; 3]) {
    let h = std::array::from_fn(|j| {
        let a = p[2*j] * x[0] + p[2*j+1] * x[1] + p[4+j];
        1.0 / (1.0 + (-a).exp())
    });
    let z = std::array::from_fn(|k| p[6+2*k] * h[0] + p[7+2*k] * h[1] + p[12+k]);
    (h, z)
}

fn loss_and_gradient(p: &Params, x: [f64; 2], target: usize) -> (f64, Params) {
    let (h, z) = forward(p, x);
    let (loss, dz) = softmax_loss(z, target);
    let mut g = [0.0; 15];
    for (k, d) in dz.iter().copied().enumerate() {
        g[12+k] = d;
        for (j, v) in h.iter().copied().enumerate() {
            g[6+2*k+j] = d*v;
        }
    }
    for (j, v) in h.into_iter().enumerate() {
        let back: f64 = (0..3).map(|k| p[6+2*k+j] * dz[k]).sum();
        let da = back * v * (1.0-v);
        g[4+j] = da;
        for i in 0..2 { g[2*j+i] = da*x[i]; }
    }
    (loss, g)
}

fn main() {
    let eps = 1e-5;
    let mut checks = 0;
    for seed in 0..3 {
        let p: Params = std::array::from_fn(|i| (((i+1)*(seed+2)*7 % 17) as f64-8.0)/9.0);
        for i in -5..=5 {
            for j in -5..=5 {
                let x = [f64::from(i)/4.0, f64::from(j)/4.0];
                for target in 0..3 {
                    let (loss, g) = loss_and_gradient(&p, x, target);
                    let updated = std::array::from_fn(|k| p[k] - 0.05*g[k]);
                    assert!(softmax_loss(forward(&updated, x).1, target).0 < loss);
                    for k in 0..15 {
                        let (mut plus, mut minus) = (p, p);
                        plus[k] += eps;
                        minus[k] -= eps;
                        let num = (softmax_loss(forward(&plus, x).1, target).0
                            - softmax_loss(forward(&minus, x).1, target).0)/(2.0*eps);
                        assert!((num-g[k]).abs() < 1e-8, "mismatch at parameter {k}");
                        checks += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checks, 16335);
    for target in 0..3 {
        let z = [1000.0, 1000.0, -1000.0];
        let (loss, dz) = softmax_loss(z, target);
        assert!(loss.is_finite() && dz.iter().sum::<f64>().abs() < 1e-14);
        let expected = 2.0_f64.ln() + if target == 2 { 2000.0 } else { 0.0 };
        assert!((loss - expected).abs() < 1e-12);
        assert_eq!((loss, dz), softmax_loss(z.map(|v| v + 5000.0), target));
    }
    println!("16,335 gradient coordinates checked; 1,089 local descent cases");
    println!("Extreme-logit oracle and shift invariance passed");
}
