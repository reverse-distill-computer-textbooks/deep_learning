# Reading Plan

A differentiable model is not a working learning system on its own. Separate the forward computation, how parameters are chosen, and how an untouched evaluation set measures the result. A low training loss can coexist with the wrong data split, decision threshold, or deployment metric.

Before the gradient lab, predict why adding 5,000 to every logit should leave cross-entropy unchanged. Then use the [Python](../examples/gradient_check.py) and [Rust](../examples/gradient_check.rs) versions to check the calculation and its derivative. The test uses fixed synthetic inputs and an independently evaluated parameter perturbation, not a training benchmark.

![Forward pass and reverse gradient flow through a small classifier](../images/gradient-flow.svg)

Use the part introductions to choose a route. The three parts build from notation and baselines through trainable networks to models with latent variables and approximate inference. This is a guide to the 2016 edition, not a catalog of architectures introduced afterward.
