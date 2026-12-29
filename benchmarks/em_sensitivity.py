"""Paired EM cap and floor sensitivity on independent synthetic audit rows."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from blindspot.core import Batch, Float, SliceConfig
from blindspot.discovery import Discoverer
from blindspot.statistics import validate

SEEDS = range(46000, 46012)
REGIMES = {"overlap": 0.4, "compact": 0.015}
ROWS_PER_ROLE = 600
REFERENCE = SliceConfig(k=3, dimensions=None, confidence_feature=False)
VARIANTS = {
    "reference": REFERENCE,
    "cap_500": replace(REFERENCE, max_iter=500),
    "floor_1e-4": replace(REFERENCE, variance_floor=1e-4),
    "floor_1e-2": replace(REFERENCE, variance_floor=1e-2),
}
METHODS = ("aware", "gmm")


def sample_seed(seed: int, compact_scale: float) -> tuple[Batch, Batch]:
    """Draw independent discovery and confirmation roles, with shared settings across variants."""
    means = np.array([[1.0, 0.1, 0.45], [1.0, -0.1, 0.2], [1.0, 0.25, -0.25]])
    scales = np.array([0.4, 0.4, compact_scale])
    error_rates = np.array([0.08, 0.12, 0.27])
    roles = []
    for role, stream in zip(
        ("discovery", "confirmation"), np.random.SeedSequence(seed).spawn(2), strict=True
    ):
        rng = np.random.default_rng(stream)
        latent = rng.choice(3, size=ROWS_PER_ROLE, p=[0.35, 0.35, 0.30])
        features = means[latent] + rng.normal(size=(ROWS_PER_ROLE, 3)) * scales[latent, None]
        errors = rng.random(ROWS_PER_ROLE) < error_rates[latent]
        roles.append(
            Batch(
                [f"{role}-{i}" for i in range(ROWS_PER_ROLE)],
                features,
                probabilities=np.tile([0.75, 0.25], (ROWS_PER_ROLE, 1)),
                labels=errors.astype(int),
            )
        )
    return roles[0], roles[1]


def aligned_columns(reference: Float, variant: Float) -> np.ndarray:
    """Map each reference component to the variant component with maximum joint hard overlap."""
    k = reference.shape[1]
    reference_labels, variant_labels = reference.argmax(1), variant.argmax(1)
    overlap = np.bincount(k * reference_labels + variant_labels, minlength=k * k)
    _, variant_columns = linear_sum_assignment(overlap.reshape(k, k), maximize=True)
    return variant_columns


def run_seed(seed: int, compact_scale: float) -> list[dict]:
    discovery, confirmation = sample_seed(seed, compact_scale)
    results = []
    for method in METHODS:
        memberships, fits = {}, {}
        # Compute every assignment from features and probabilities before testing any slice.
        for variant, config in VARIANTS.items():
            discoverer = Discoverer(config, method=method, seed=seed).fit(discovery)
            fit = discoverer.mixture_
            assert fit is not None
            fits[variant] = {
                "converged": fit.converged_,
                "n_iter": fit.n_iter_,
                "last_abs_objective_delta": abs(fit.history_[-1] - fit.history_[-2]),
                "clamped_variances": int(np.count_nonzero(fit.variances_ == config.variance_floor)),
            }
            memberships[variant] = discoverer.membership(
                confirmation.embeddings, confirmation.probabilities
            )

        reference = memberships["reference"]
        reference_labels = reference.argmax(1)
        for variant, config in VARIANTS.items():
            membership = memberships[variant]
            columns = (
                np.arange(config.k)
                if variant == "reference"
                else aligned_columns(reference, membership)
            )
            aligned = membership[:, columns]
            # Invert the permutation rather than rerunning argmax: tied scores keep the
            # original model's assignment and therefore its validation semantics.
            labels = membership.argmax(1)
            aligned_labels = np.argsort(columns)[labels]
            evidence = validate(labels, confirmation.errors, config, seed=seed)
            results.append(
                {
                    "seed": seed,
                    "method": method,
                    "variant": variant,
                    **fits[variant],
                    "hard_change_fraction": float(np.mean(reference_labels != aligned_labels)),
                    "mean_soft_total_variation": float(
                        np.abs(reference - aligned).sum(1).mean() / 2
                    ),
                    "statuses": [evidence[j].status for j in columns],
                    "support": [evidence[j].n for j in columns],
                }
            )
    return results


def main() -> None:
    report = {
        "experiment_id": "em-sensitivity-synthetic-v1",
        "rows_per_role": ROWS_PER_ROLE,
        "regime_scales": REGIMES,
        "variants": {variant: asdict(config) for variant, config in VARIANTS.items()},
        "runs": {
            regime: [row for seed in SEEDS for row in run_seed(seed, scale)]
            for regime, scale in REGIMES.items()
        },
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
