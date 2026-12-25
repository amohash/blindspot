import numpy as np

from benchmarks.repeated_subject_null import (
    ROW_GROUPS,
    ROWS_PER_SUBJECT,
    SUBJECT_GROUPS,
    simulate_errors,
    trial,
)


def test_perfect_dependence_repeats_one_error_per_subject():
    errors = simulate_errors(seed=14000, correlation=1.0)

    assert errors.shape == (len(SUBJECT_GROUPS), ROWS_PER_SUBJECT)
    np.testing.assert_array_equal(errors, np.repeat(errors[:, :1], ROWS_PER_SUBJECT, axis=1))
    np.testing.assert_array_equal(ROW_GROUPS[::ROWS_PER_SUBJECT], SUBJECT_GROUPS)


def test_subject_comparator_uses_first_row_of_each_subject(monkeypatch):
    # All subjects have a correct first row, but slice 0 has many later errors.
    # Only the row-level audit should confirm the slice.
    errors = np.zeros((len(SUBJECT_GROUPS), ROWS_PER_SUBJECT), dtype=bool)
    errors[SUBJECT_GROUPS == 0, 1:] = True
    monkeypatch.setattr("benchmarks.repeated_subject_null.simulate_errors", lambda *_: errors)

    assert trial(seed=14000, correlation=0.0) == (True, False)
