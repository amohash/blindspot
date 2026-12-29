from dataclasses import asdict

import numpy as np

from benchmarks.em_sensitivity import (
    REFERENCE,
    ROWS_PER_ROLE,
    VARIANTS,
    aligned_columns,
    run_seed,
    sample_seed,
)


def test_em_sensitivity_alignment_ignores_component_renumbering():
    reference = np.array([[0.8, 0.15, 0.05], [0.2, 0.7, 0.1], [0.15, 0.05, 0.8]])
    reordered = reference[:, [2, 0, 1]]
    np.testing.assert_array_equal(aligned_columns(reference, reordered), [1, 2, 0])
    np.testing.assert_array_equal(reordered[:, aligned_columns(reference, reordered)], reference)


def test_em_sensitivity_variants_change_only_one_factor():
    baseline = asdict(REFERENCE)
    expected = {
        "reference": {},
        "cap_500": {"max_iter": 500},
        "floor_1e-4": {"variance_floor": 1e-4},
        "floor_1e-2": {"variance_floor": 1e-2},
    }
    for name, config in VARIANTS.items():
        changes = {key: value for key, value in asdict(config).items() if baseline[key] != value}
        assert changes == expected[name]


def test_em_sensitivity_sample_roles_are_disjoint_and_repeatable():
    discovery, confirmation = sample_seed(46000, 0.015)
    repeated_discovery, repeated_confirmation = sample_seed(46000, 0.015)
    assert set(discovery.ids).isdisjoint(confirmation.ids)
    assert not np.array_equal(discovery.embeddings, confirmation.embeddings)
    for left, right in ((discovery, repeated_discovery), (confirmation, repeated_confirmation)):
        assert len(left) == ROWS_PER_ROLE
        np.testing.assert_array_equal(left.embeddings, right.embeddings)
        np.testing.assert_array_equal(left.errors, right.errors)


def test_em_sensitivity_seed_reports_both_methods_and_all_variants():
    results = run_seed(46000, 0.015)
    assert len(results) == 2 * len(VARIANTS)
    assert {(row["method"], row["variant"]) for row in results} == {
        (method, variant) for method in ("aware", "gmm") for variant in VARIANTS
    }
    for row in results:
        assert sum(row["support"]) == ROWS_PER_ROLE
        assert len(row["support"]) == len(row["statuses"]) == REFERENCE.k
        assert 1 <= row["n_iter"] <= VARIANTS[row["variant"]].max_iter
        assert 0 <= row["hard_change_fraction"] <= 1
        assert 0 <= row["mean_soft_total_variation"] <= 1
        if row["variant"] == "reference":
            assert row["hard_change_fraction"] == row["mean_soft_total_variation"] == 0
