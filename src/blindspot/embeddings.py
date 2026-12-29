"""Feature geometry fitted on discovery rows only."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .core import Float, matrix, positive_int


def unit_rows(vectors: ArrayLike) -> Float:
    """L2 normalization with zero mapped to zero."""
    original = np.asarray(vectors)
    if original.ndim != 2 or min(original.shape) < 1 or original.dtype.kind not in "fiu":
        raise ValueError("matrix must be a nonempty, two-dimensional numeric array")
    # Work in the output buffer. Bound validation, absolute values and norm temporaries
    # to roughly a MiB each, even for large memory-mapped float32 inputs.
    out = np.empty(original.shape, dtype=float)
    step = max(1, 131072 // (out.size // len(out)))
    for start in range(0, len(out), step):
        part = out[start : start + step]
        part[:] = original[start : start + step]
        if not np.isfinite(part).all():
            raise ValueError("matrix contains non-finite values")
        scale = np.max(abs(part), axis=1, keepdims=True)
        part /= np.where(scale > 0, scale, 1)
        norm = np.linalg.norm(part, axis=1, keepdims=True)
        part /= np.where(norm > 0, norm, 1)
    return out


class PCA:
    """Centered thin SVD with a deterministic loading sign convention."""

    def __init__(self, dimensions: int):
        self.dimensions = positive_int(dimensions, "dimensions")

    def fit(self, vectors: ArrayLike) -> PCA:
        x = matrix(vectors)
        if len(x) < 2 or self.dimensions > min(x.shape):
            raise ValueError("PCA needs ≥2 rows and dimensions ≤ min(rows, columns)")
        self.mean_ = x.mean(0)
        _, s, v = np.linalg.svd(x - self.mean_, full_matrices=False)
        v = v[: self.dimensions]
        pivots = v[np.arange(len(v)), np.argmax(abs(v), axis=1)]
        self.components_ = v * np.sign(pivots[:, None])
        self.explained_variance_ = s[: self.dimensions] ** 2 / (len(x) - 1)
        return self

    def transform(self, vectors: ArrayLike) -> Float:
        if not hasattr(self, "mean_"):
            raise RuntimeError("fit PCA before projection")
        x = matrix(vectors)
        if x.shape[1] != len(self.mean_):
            raise ValueError("PCA feature width changed")
        return (x - self.mean_) @ self.components_.T
