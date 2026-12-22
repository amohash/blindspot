import numpy as np
import pytest

from blindspot import Auditor, SliceConfig


def evaluation(n):
    return dict(
        ids=[f"sample-{i}" for i in range(n)],
        embeddings=np.arange(n * 2, dtype=float).reshape(n, 2),
        labels=np.arange(n) % 2,
        logits=np.tile([0.2, 0.8], (n, 1)),
        config=SliceConfig(k=2),
    )


def roles(audit):
    return [audit.calibration.ids, audit.discovery.ids, audit.raw_confirmation.ids]


def test_grouped_partitions_are_disjoint_complete_and_seeded():
    groups = [f"subject-{i % 9}" for i in range(31)]
    data = evaluation(len(groups))
    subject = dict(zip(data["ids"], groups, strict=True))
    owner = Auditor.from_arrays(**data, groups=groups, seed=7)
    first = roles(owner.run(stage="prepared"))
    assert first == roles(owner.run(stage="prepared"))
    assert first == roles(Auditor.from_arrays(**data, groups=groups, seed=7).run(stage="prepared"))
    assert len([row for part in first for row in part]) == len(groups)
    assert {row for part in first for row in part} == set(data["ids"])
    partition_groups = [{subject[row] for row in part} for part in first]
    assert all(partition_groups)
    assert sum(map(len, partition_groups)) == len(set(groups))
    assert first != roles(Auditor.from_arrays(**data, groups=groups, seed=8).run(stage="prepared"))


def test_grouped_none_preserves_exact_row_split():
    data = evaluation(23)
    seed = 12
    order = np.random.default_rng(seed).permutation(len(data["ids"]))
    expected = [
        tuple(data["ids"][i] for i in part) for part in (order[:4], order[4:13], order[13:])
    ]
    assert roles(Auditor.from_arrays(**data, seed=seed).run(stage="prepared")) == expected
    assert (
        roles(Auditor.from_arrays(**data, groups=None, seed=seed).run(stage="prepared")) == expected
    )


@pytest.mark.parametrize(
    "groups",
    [
        [1, 2],
        "abcde",
        [1, 1, 1, 2, 2],
        [1, 2, 3, 4, None],
        [1, 2, 3, 4, float("nan")],
        [1, 2, 3, 4, ""],
        [1, 2, 3, 4, [5]],
        [1, 2, 3, 4, True],
    ],
)
def test_grouped_rejects_invalid_input(groups):
    with pytest.raises(ValueError, match="group"):
        Auditor.from_arrays(**evaluation(5), groups=groups).run(stage="prepared")


def test_grouped_integer_ids_and_insufficient_discovery():
    groups = np.repeat(np.arange(5), 3)
    data = evaluation(len(groups))
    assert roles(Auditor.from_arrays(**data, groups=groups).run(stage="prepared"))
    data["config"] = SliceConfig(k=7)
    with pytest.raises(ValueError, match=r"insufficient.*discovery"):
        Auditor.from_arrays(**data, groups=groups).run(stage="prepared")


def test_grouped_rejects_reordered_evaluation_rows():
    groups = [i % 5 for i in range(15)]
    owner = Auditor.from_arrays(**evaluation(len(groups)), groups=groups)
    original = roles(owner.run(stage="prepared"))
    groups.reverse()
    assert roles(owner.run(stage="prepared")) == original
    owner.dataset = owner.dataset.take(np.arange(len(groups))[::-1])
    with pytest.raises(ValueError, match="group IDs no longer align"):
        owner.run(stage="prepared")
