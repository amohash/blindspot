"""Measure confirmation false positives with repeated subjects under a global null."""

import argparse
import json

import numpy as np

from blindspot.core import SliceConfig, positive_int
from blindspot.statistics import validate, wilson

SEED_START = 14000
CORRELATIONS = (0.0, 0.1, 0.3, 0.6, 1.0)
SUBJECTS_PER_GROUP = 30
ROWS_PER_SUBJECT = 6
ERROR_RATE = 0.12
# The bootstrap intervals do not enter the decision; do not interpret them here.
CONFIG = SliceConfig(k=8, bootstrap=20)
SUBJECT_GROUPS = np.repeat(np.arange(CONFIG.k), SUBJECTS_PER_GROUP)
ROW_GROUPS = np.repeat(SUBJECT_GROUPS, ROWS_PER_SUBJECT)


def simulate_errors(seed: int, correlation: float) -> np.ndarray:
    """Draw exchangeable Bernoulli errors with the requested within-subject correlation."""
    rng = np.random.default_rng(seed)
    n = len(SUBJECT_GROUPS)
    shape = (n, ROWS_PER_SUBJECT)
    common_error = rng.random((n, 1)) < ERROR_RATE
    individual_error = rng.random(shape) < ERROR_RATE
    inherit = rng.random(shape) < np.sqrt(correlation)
    return np.where(inherit, common_error, individual_error)


def trial(seed: int, correlation: float) -> tuple[bool, bool]:
    errors = simulate_errors(seed, correlation)
    rows = validate(ROW_GROUPS, errors.ravel(), CONFIG, seed=seed)
    # Choose the first row for every subject before observing any error.
    subjects = validate(SUBJECT_GROUPS, errors[:, 0], CONFIG, seed=seed)
    return any(row.confirmed for row in rows), any(subject.confirmed for subject in subjects)


def summarize(count: int, repeats: int) -> dict:
    return {"any_confirmed": count, "fraction": count / repeats, "ci": wilson(count, repeats)}


def run(repeats: int) -> dict:
    repeats = positive_int(repeats, "repeats")
    conditions = []
    for correlation in CORRELATIONS:
        row_count = subject_count = 0
        for seed in range(SEED_START, SEED_START + repeats):
            rows, subjects = trial(seed, correlation)
            row_count += rows
            subject_count += subjects
        conditions.append(
            {
                "correlation": correlation,
                "row_level": summarize(row_count, repeats),
                "one_row_per_subject": summarize(subject_count, repeats),
            }
        )
    return {
        "experiment": "repeated-subject-null-v1",
        "repeats_per_condition": repeats,
        "seed_start": SEED_START,
        "groups": CONFIG.k,
        "subjects_per_group": SUBJECTS_PER_GROUP,
        "rows_per_subject": ROWS_PER_SUBJECT,
        "error_rate": ERROR_RATE,
        "alpha": CONFIG.alpha,
        "min_support": CONFIG.min_support,
        "conditions": conditions,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repeats", type=int, default=2000)
    opts = cli.parse_args()
    if opts.repeats < 1:
        cli.error("--repeats must be at least 1")
    print(json.dumps(run(opts.repeats), indent=2))
