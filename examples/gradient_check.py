"""Tiny 2→2→3 classifier: check every weight and bias using finite differences."""
from itertools import product
from math import exp, isclose, isfinite, log


def softmax_loss(z, target):
    """Return cross-entropy and logit gradient without exponentiating raw logits."""
    m = max(z)
    shifted = [v - m for v in z]
    terms = [exp(v) for v in shifted]
    total = sum(terms)
    loss = log(total) - shifted[target]
    return loss, [v / total - float(k == target) for k, v in enumerate(terms)]


def forward(p, x):
    h = [1 / (1 + exp(-sum(p[2*j+i] * x[i] for i in range(2)) - p[4+j]))
         for j in range(2)]
    z = [sum(p[6 + 2*k+j] * h[j] for j in range(2)) + p[12+k] for k in range(3)]
    return h, z


def loss_and_gradient(p, x, target):
    h, z = forward(p, x)
    loss, dz = softmax_loss(z, target)
    g = [0.0] * len(p)
    for k in range(3):
        g[12+k] = dz[k]
        for j in range(2):
            g[6+2*k+j] = dz[k] * h[j]
    for j in range(2):
        da = sum(p[6+2*k+j] * dz[k] for k in range(3)) * h[j] * (1-h[j])
        g[4+j] = da
        for i in range(2):
            g[2*j+i] = da * x[i]
    return loss, g


def main():
    eps = 1e-5
    checks = 0
    for seed in range(3):
        p = [(((i+1)*(seed+2)*7) % 17 - 8) / 9 for i in range(15)]
        for i, j, target in product(range(-5, 6), range(-5, 6), range(3)):
            x = [i / 4, j / 4]
            loss, g = loss_and_gradient(p, x, target)
            updated = [u - 0.05*v for u, v in zip(p, g)]
            assert softmax_loss(forward(updated, x)[1], target)[0] < loss
            for k, grad in enumerate(g):
                plus, minus = p.copy(), p.copy()
                plus[k] += eps
                minus[k] -= eps
                num = (softmax_loss(forward(plus, x)[1], target)[0]
                       - softmax_loss(forward(minus, x)[1], target)[0]) / (2*eps)
                assert abs(grad-num) < 1e-8, (seed, x, target, k, grad, num)
                checks += 1
    assert checks == 16335
    for target in range(3):
        z = [1000.0, 1000.0, -1000.0]
        loss, dz = softmax_loss(z, target)
        assert isfinite(loss) and isclose(sum(dz), 0, abs_tol=1e-14)
        assert isclose(loss, log(2) + (2000 if target == 2 else 0), abs_tol=1e-12)
        assert (loss, dz) == softmax_loss([v+5000 for v in z], target)
    print("16,335 gradient coordinates checked; 1,089 local descent cases")
    print("Extreme-logit oracle and shift invariance passed")


if __name__ == "__main__":
    main()
