"""Public orchestration for frozen classification audits."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .active_learning import DEFAULT_WEIGHTS, Weights, acquire
from .adapters import Adapter, Dataset
from .core import (
    DEFAULT_SLICES,
    Batch,
    Float,
    Metadata,
    SliceConfig,
    check_disjoint,
    positive_int,
    valid_text,
)
from .discovery import METHODS, Discoverer
from .refit import Refit, RoleHistory, fit_head
from .statistics import SliceEvidence, validate
from .training import LinearHead
from .uncertainty import calibrate, uncertainty

logger = logging.getLogger("blindspot")
Document = dict[str, Any]
Progress = Callable[[str], None]


def _rss() -> float | None:
    import sys

    try:
        import resource
    except ImportError:
        return None
    return float(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024)
    )


class Auditor:
    """Run automatic splits or supply independently sampled calibration, discovery and confirmation batches."""

    def __init__(
        self,
        model: Adapter | None = None,
        dataset: Dataset | Batch | None = None,
        *,
        discovery: Batch | None = None,
        confirmation: Batch | None = None,
        calibration: Batch | None = None,
        task: str = "image_classification",
        model_name: str = "Classifier",
        dataset_name: str = "Evaluation",
        class_names: Sequence[str] | None = None,
        config: SliceConfig = DEFAULT_SLICES,
        method: str = "aware",
        seed: int = 0,
        progress: Progress | None = None,
    ):
        if task not in ("image_classification", "text_classification"):
            raise ValueError("task must be image_classification or text_classification")
        if method not in METHODS:
            raise ValueError(f"discovery method must be one of {METHODS}")
        if not all(valid_text(n) for n in (model_name, dataset_name)):
            raise ValueError("provide nonempty model and dataset names")
        if isinstance(class_names, str):
            raise ValueError("provide a sequence of names, one per class")
        if dataset is None:
            if discovery is None or confirmation is None:
                raise ValueError("provide either dataset or discovery and confirmation")
        elif any(b is not None for b in (discovery, confirmation, calibration)):
            raise ValueError("do not combine automatic and explicit splits")
        if not isinstance(config, SliceConfig):
            raise ValueError("config must be a SliceConfig")
        self.model = model
        self.dataset = dataset
        self.task = task
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.class_names = class_names
        self.config = config
        self.seed = positive_int(seed, "seed", 0)
        self.method = method
        self.progress = progress
        self._roles = (discovery, confirmation, calibration)
        self._group_rows: tuple[tuple[int, ...], ...] | None = None
        self._group_ids: tuple[str, ...] | None = None

    @classmethod
    def from_arrays(
        cls,
        *,
        ids: Sequence[str],
        embeddings: ArrayLike,
        labels: ArrayLike,
        logits: ArrayLike | None = None,
        probabilities: ArrayLike | None = None,
        predictions: ArrayLike | None = None,
        metadata: Sequence[Metadata] | None = None,
        groups: Sequence[str | int] | np.ndarray | None = None,
        **kwargs: Any,
    ) -> Auditor:
        """Import an evaluation batch, optionally splitting by whole subject groups."""
        owner = cls(
            dataset=Batch(
                ids,
                embeddings,
                labels=labels,
                logits=logits,
                probabilities=probabilities,
                predictions=predictions,
                metadata=metadata,
            ),
            **kwargs,
        )
        if groups is not None:
            if (
                isinstance(groups, (str, bytes))
                or not isinstance(groups, (Sequence, np.ndarray))
                or (isinstance(groups, np.ndarray) and groups.ndim != 1)
                or len(groups) != len(ids)
            ):
                raise ValueError("provide one group ID per evaluation row")
            by_group: dict[str | int, list[int]] = {}
            for i, group in enumerate(groups):
                if isinstance(group, (bool, np.bool_)):
                    raise ValueError("group IDs must be nonempty strings or integers")
                if isinstance(group, (int, np.integer)):
                    key: str | int = int(group)
                elif isinstance(group, str) and valid_text(group):
                    key = group
                else:
                    raise ValueError("group IDs must be nonempty strings or integers")
                by_group.setdefault(key, []).append(i)
            if len(by_group) < 3:
                raise ValueError(
                    "automatic group splitting requires at least three distinct groups"
                )
            owner._group_rows = tuple(tuple(rows) for rows in by_group.values())
            owner._group_ids = tuple(ids)
        return owner

    @classmethod
    def from_partitions(
        cls,
        discovery: Batch,
        confirmation: Batch,
        *,
        calibration: Batch | None = None,
        **kwargs: Any,
    ) -> Auditor:
        """Supply external roles. Without a calibration set, temperature stays at one."""
        return cls(
            discovery=discovery, confirmation=confirmation, calibration=calibration, **kwargs
        )

    def _notify(self, stage: str) -> None:
        logger.info("audit stage %s", stage)
        if self.progress:
            self.progress(stage)

    def _extract(self, source: Dataset | Batch) -> Batch:
        if isinstance(source, Batch):
            return source
        if self.model is None or not hasattr(self.model, "extract"):
            raise ValueError("provide an adapter with extract(dataset) for model inputs")
        ids = tuple(source.ids)
        extracted = self.model.extract(source)
        if not isinstance(extracted, Batch) or extracted.ids != ids:
            raise ValueError("the adapter must return one Batch preserving every input ID in order")
        if (source.labels is None) != (extracted.labels is None) or (
            source.labels is not None and not np.array_equal(source.labels, extracted.labeled())
        ):
            raise ValueError("the adapter must preserve the dataset labels or unlabeled status")
        return extracted

    def _split(self, batch: Batch) -> tuple[Batch, Batch, Batch]:
        group_rows = self._group_rows
        if group_rows is not None and batch.ids != self._group_ids:
            raise ValueError("group IDs no longer align with the evaluation rows")
        n = len(batch) if group_rows is None else len(group_rows)
        n_cal = max(1, n // 5)
        n_dis = (n - n_cal) // 2
        order = np.random.default_rng(self.seed).permutation(n)
        partitions = (order[:n_cal], order[n_cal : n_cal + n_dis], order[n_cal + n_dis :])
        if group_rows is None:
            c_rows, d_rows, v_rows = partitions
        else:
            c_rows, d_rows, v_rows = (
                np.array([i for group in part for i in group_rows[group]], dtype=int)
                for part in partitions
            )
        if len(d_rows) < self.config.k:
            message = (
                "insufficient rows for automatic split"
                if group_rows is None
                else "insufficient discovery rows for automatic group split"
            )
            raise ValueError(f"{message}. Reduce k or supply more data")
        return batch.take(c_rows), batch.take(d_rows), batch.take(v_rows)

    def run(self, *, stage: str = "validated") -> Audit:
        """Execute through prepared, discovered or validated. Completed steps are idempotent."""
        if stage not in ("prepared", "discovered", "validated"):
            raise ValueError("unknown audit stage")
        started = perf_counter()
        self._notify("preparing")
        d, v, c = self._roles
        if self.dataset is not None:
            batch = self._extract(self.dataset)
            c, d, v = self._split(batch)
        if d is None or v is None:
            raise ValueError("missing discovery or confirmation data")
        roles = {"discovery": d, "confirmation": v}
        if c is not None:
            roles["calibration"] = c
        check_disjoint(**roles)
        for part in roles.values():
            part.labeled()
        count = d.probabilities.shape[1]
        names = (
            [str(i) for i in range(count)] if self.class_names is None else list(self.class_names)
        )
        if len(names) != count or any(not valid_text(s) for s in names) or len(set(names)) != count:
            raise ValueError("provide one unique display name per class")
        self._notify("calibrating" if c is not None else "uncalibrated")
        temp = 1.0 if c is None else calibrate(c.logits, c.labeled())
        audit = Audit(self, d, v, c, temp, names)
        audit._record_time(started)
        if stage in {"discovered", "validated"}:
            audit.discover_slices()
        if stage == "validated":
            audit.validate_slices()
        self._notify("complete")
        return audit


class Audit:
    """One fitted audit. Use the same feature and class conventions at transfer time."""

    def __init__(
        self,
        owner: Auditor,
        d: Batch,
        v: Batch,
        c: Batch | None,
        temperature: float,
        names: list[str],
    ):
        # Lock this run to its original settings even when the caller reuses
        # the Auditor. The model adapter itself stays shared for pool inference.
        self.owner = copy(owner)
        self.owner.dataset = None
        self.owner._roles = (None, None, None)
        self.owner._group_rows = None
        self.owner._group_ids = None
        self.temperature = temperature
        self.class_names = names
        self.discovery = d if temperature == 1 else d.scaled(temperature)
        self.raw_confirmation = v
        self.confirmation = v if temperature == 1 else v.scaled(temperature)
        self.calibration = c
        self.discoverer: Discoverer | None = None
        self._evidence: tuple[SliceEvidence, ...] = ()
        self.elapsed_seconds = 0.0
        self.peak_mib: float | None = None
        self.queue: list[Document] = []
        self.queue_info: Document | None = None
        self._selection: Batch | None = None
        self._history = RoleHistory(discovery=d, confirmation=v, calibration=c)

    def _record_time(self, started: float) -> None:
        self.elapsed_seconds += perf_counter() - started
        self.peak_mib = _rss()

    @property
    def evidence(self) -> list[SliceEvidence]:
        """A copy of the current evidence in component order."""
        return list(self._evidence)

    def discover_slices(self) -> Discoverer:
        """Fit only on discovery, returning the frozen transfer model."""
        if self.discoverer is None:
            started = perf_counter()
            self.owner._notify("discovering")
            self.discoverer = Discoverer(self.owner.config, self.owner.method, self.owner.seed).fit(
                self.discovery
            )
            self._record_time(started)
        return self.discoverer

    def validate_slices(self) -> list[SliceEvidence]:
        """Test all frozen groups on untouched confirmation labels once."""
        if not self._evidence:
            model = self.discover_slices()
            started = perf_counter()
            self.owner._notify("confirming")
            v = self.confirmation
            assignments = model.membership(v.embeddings, v.probabilities).argmax(1)
            self._evidence = tuple(
                validate(assignments, v.errors, self.owner.config, seed=self.owner.seed)
            )
            self._record_time(started)
        return self.evidence

    def membership(self, batch: Batch) -> Float:
        """Assign raw (unscaled) predictions. No label or metadata is needed."""
        p = (
            batch.probabilities
            if self.temperature == 1
            else batch.scaled(self.temperature).probabilities
        )
        return self.discover_slices().membership(batch.embeddings, p)

    def recommend_samples(
        self,
        pool: Dataset | Batch,
        budget: int,
        *,
        strategy: str = "failure",
        anchors: Batch | None = None,
        weights: Weights = DEFAULT_WEIGHTS,
    ) -> list[Document]:
        """Rank an unlabeled pool. Anchors are a disjoint sample of original training rows."""
        budget = positive_int(budget, "budget", 0)
        if pool.labels is not None:
            raise ValueError("supply an unlabeled pool, without ground truth")
        raw = self.owner._extract(pool)
        roles = {"pool": raw, "discovery": self.discovery, "confirmation": self.confirmation}
        if self.calibration is not None:
            roles["calibration"] = self.calibration
        if anchors is not None:
            roles["anchors"] = anchors
        check_disjoint(**roles)
        self._history.check(pool=raw, training=anchors)
        self.validate_slices()
        data = raw.scaled(self.temperature) if self.temperature != 1 else raw
        m = self.discover_slices().membership(data.embeddings, data.probabilities)
        choice = acquire(
            data.embeddings,
            data.probabilities,
            budget,
            strategy=strategy,
            weights=weights,
            membership=m,
            evidence=self.evidence,
            anchors=None if anchors is None else anchors.embeddings,
            seed=self.owner.seed,
        )
        entropy = uncertainty(data.probabilities)["entropy"]
        self.queue = [
            {
                "rank": rank + 1,
                "id": data.ids[i],
                "score": float(choice.scores[rank]),
                "group": int(m[i].argmax()),
                "membership": float(m[i].max()),
                "prediction": int(data.predictions[i]),
                "confidence": float(data.probabilities[i].max()),
                "entropy": float(entropy[i]),
                "metadata": dict(data.metadata[i]),
            }
            for rank, i in enumerate(choice.indices)
        ]
        self._selection = raw.take(choice.indices).without_labels() if budget else None
        self._history.remember(pool=raw, training=anchors)
        self.queue_info = {
            "budget": budget,
            "strategy": strategy,
            "anchors": 0 if anchors is None else len(anchors),
            "pool": len(raw),
            "weights": asdict(weights),
        }
        return deepcopy(self.queue)

    def refit_head(
        self,
        training: Batch,
        labels: Mapping[str, int] | None = None,
        *,
        weighting: str = "erm",
        strength: float = 3.0,
        l2: float = 0.001,
        initial: LinearHead | None = None,
        validation: Batch | None = None,
        patience: int = 8,
    ) -> Refit:
        """Refit a linear classifier on the original features and optional latest queue labels.

        Pass a complete ID to class-index mapping for the latest queue or omit it
        to use only the original labeled training batch. All scores and embeddings
        must follow the audited model's conventions.
        """
        return fit_head(
            self,
            training,
            labels,
            self._selection,
            self._history,
            weighting=weighting,
            strength=strength,
            l2=l2,
            initial=initial,
            validation=validation,
            patience=patience,
        )

    def snapshot(self) -> Document:
        """Serializable artifact for local reports, API views and matched comparisons."""
        self.validate_slices()
        from .reporting import build_snapshot

        return build_snapshot(self)

    def export_report(self, path: str | Path, redact: bool = False) -> Path:
        """Write a standalone HTML or a complete JSON audit including local metadata.

        With ``redact=True`` sample IDs, row-level metadata, metadata
        associations, the labeling queue and stored-run provenance are
        removed; aggregate metrics, intervals and calibration are kept, as
        are the model, dataset and class names.
        """
        from .reporting import export_report

        return export_report(self.snapshot(), Path(path), redact=redact)


def compare(reference: Document, current: Document) -> Document:
    """Compare on identical confirmation IDs and labels, retaining reference slice assignments."""
    if reference["class_names"] != current["class_names"]:
        raise ValueError("class names and ordering must match")
    old = reference["samples"]
    by_id = {r["id"]: r for r in current["samples"]}
    if (
        len(current["samples"]) != len(by_id)
        or len(old) != len(by_id)
        or {r["id"] for r in old} != set(by_id)
    ):
        raise ValueError("confirmation IDs must match between runs")
    matched = [by_id[r["id"]] for r in old]
    if any(x["label"] != y["label"] for x, y in zip(old, matched, strict=True)):
        raise ValueError("confirmation labels must match between runs")
    groups = []
    supported_before = []
    supported_after = []
    for item in reference["slices"]:
        g = item["group"]
        idx = [i for i, r in enumerate(old) if r["group"] == g]
        if not idx:
            continue
        before = sum(old[i]["correct"] for i in idx) / len(idx)
        after = sum(matched[i]["correct"] for i in idx) / len(idx)
        if item["status"] != "insufficient":
            supported_before.append(before)
            supported_after.append(after)
        groups.append(
            {
                "group": g,
                "n": len(idx),
                "before": before,
                "after": after,
                "delta": after - before,
                "regression": after < before,
            }
        )
    return {
        "before": {
            **reference["metrics"],
            **reference["resources"],
            "worst_supported_slice": min(supported_before, default=None),
        },
        "after": {
            **current["metrics"],
            **current["resources"],
            "worst_supported_slice": min(supported_after, default=None),
        },
        "groups": groups,
        "reference": reference["model_name"],
        "current": current["model_name"],
        "n": len(old),
    }
