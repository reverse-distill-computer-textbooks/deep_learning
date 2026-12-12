# Deep Learning: study companion

Original notes for Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning* (MIT Press, 2016; ISBN 9780262035613). The companion follows the book’s chapter and section numbers with editorial labels. It focuses on why a method is useful, when to use it, and how to check that it is working. Each chapter is written to be studied on its own, with derivations, worked examples and solved practice problems; the book remains the reference for its figures, exercises and wider treatment, and these notes do not reproduce its figures, problems, or text.

## Read and run

Clone this repository and serve the root with `python3 -m http.server 8000`; then open <http://localhost:8000>. The reader provides full-text search, chapter navigation, section deep links and highlighted source previews. Markdown is also available directly under [chapters/](chapters/).

```sh
python3 examples/gradient_check.py
rustc --edition=2021 examples/gradient_check.rs -o /tmp/gradient-check
/tmp/gradient-check
```

The no-dependency programs independently check each of 15 weights and biases against centered finite differences on a tiny 2→2→3 classifier: 16,335 coordinates and 1,089 one-step local descent checks. An extreme-logit fixture independently checks the stable cross-entropy result and invariance to a common logit shift. This tests differentiation and numerical behavior, not generalization or production training.

The convolution pair checks direct cross-correlation against explicit patch extraction on 24,576 input/kernel/padding/stride cases, including a separate asymmetric-kernel orientation check.

```sh
python3 examples/convolution.py
rustc --edition=2021 examples/convolution.rs -o /tmp/dl-convolution
/tmp/dl-convolution
```

## Edition and license

- [Authors’ full online edition and contents](https://www.deeplearningbook.org/contents/TOC.html)
- [MIT Press edition record](https://mitpress.ublish.com/book/deep-learning)
- [MIT license](LICENSE) covers the original repository contents only.
