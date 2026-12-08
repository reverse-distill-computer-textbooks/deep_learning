# Part II · Training and Using Deep Networks

Use a feedforward baseline when each example is a fixed vector. Add convolutions when locality and weight sharing are useful or recurrence when a causal state matters. Diagnose optimization with loss and gradients, then diagnose generalization on separate data; regularization is not the first fix for a wrong gradient.

**Check:** If a smooth two-layer model cannot overfit four synthetic points, test shapes, parameter updates, and the objective before buying more data. If the small dataset overfits but validation worsens, investigate data match, capacity, and regularization.
