# Reading Plan

These notes are written to be studied on their own. Each chapter note states its learning goals, teaches the definitions and results with derivations, works at least two examples in full, lists common mistakes and exam traps, ends with a cheat sheet, and gives practice problems with complete solutions. The book (*Deep Learning*, Goodfellow, Bengio and Courville, MIT Press 2016, linked from each chapter) is the reference: turn to it for a second explanation, for further detail and for its bibliography, not because the notes depend on it.

A good way to study a chapter: read the learning goals, work through each section and redo the worked examples without looking, then attempt every practice problem before reading its solution. Where a note includes Python, run it and compare your output with the one shown.

A differentiable model is not a working learning system on its own. Separate the forward computation, how parameters are chosen, and how an untouched evaluation set measures the result. A low training loss can coexist with the wrong data split, decision threshold, or deployment metric.

Before the gradient lab, predict why adding 5,000 to every logit should leave cross-entropy unchanged. Then use the [Python](../examples/gradient_check.py) and [Rust](../examples/gradient_check.rs) versions to check the calculation and its derivative. The test uses fixed synthetic inputs and an independently evaluated parameter perturbation, not a training benchmark.

![Forward pass and reverse gradient flow through a small classifier](../images/gradient-flow.svg)

Use the part introductions to choose a route. The three parts build from notation and baselines through trainable networks to models with latent variables and approximate inference. The notes follow the chapters of the 2016 edition; they are not a catalog of architectures introduced afterward.
