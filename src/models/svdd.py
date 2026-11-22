"""Deep SVDD (FR-7). Config: configs/svdd.yaml.

What you write:
    - Copy the trained AE encoder WITHOUT biases: bias=False in Conv/Linear and
      BatchNorm with affine=False (or no BatchNorm). Otherwise the model can collapse.
    - Centre c = mean embedding of train normals after one forward pass; replace |c_i| < eps
      by +/-eps; then keep c fixed.
    - Loss = mean ||phi(x) - c||^2 with weight decay. Score = ||phi(x) - c||^2.
    - Collapse check: if all distances are ~0, it learned a trivial solution.
    - Cross-check against pyod.models.deep_svdd.DeepSVDD (needs flat vectors).
"""
