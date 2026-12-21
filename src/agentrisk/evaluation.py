"""Fit each offline model inside its split. Score fixed-prompt predictions without refitting."""

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from .data import dataset
from .metrics import score
from .offline import OfflineMonitor
from .schema import Labelled, Prediction, SeverityPrediction


def folds(groups: list[str], count: int = 5) -> Iterator[tuple[list[int], list[int]]]:
    if len(set(groups)) < count or count < 2:
        raise ValueError("need at least one distinct scenario per fold and at least two folds")
    for train, valid in GroupKFold(count).split(groups, groups=groups):
        yield train.tolist(), valid.tolist()


def grouped_report(rows, groups, predictions, count=5) -> dict:
    overall = score(rows, predictions)
    if len(groups) != len(rows):
        raise ValueError("every example needs a group")
    indexed = {p.example_id: p for p in predictions}
    reports = []
    for i, (train, test) in enumerate(folds(groups, count), 1):
        valid = [rows[j] for j in test]
        reports.append(
            {
                "fold": i,
                "train_groups": len({groups[j] for j in train}),
                "validation_groups": len({groups[j] for j in test}),
                **score(valid, [indexed[r.example_id] for r in valid]),
            }
        )
    return {"scenario_groups": len(set(groups)), "overall": overall, "folds": reports}


def offline_run(
    directory: Path, model: str, split: str, policy: str, emit: Callable, count: int = 5
) -> dict:
    train, groups = dataset(directory, "train")
    if split == "dev":
        dev, dev_groups = dataset(directory, "dev")
        if set(dev_groups) & set(groups):
            raise ValueError("scenario overlap")
        fitted = OfflineMonitor(model).fit(train)
        predictions = fitted.predict(dev, policy)
        for prediction in predictions:
            emit(prediction)
        return {"scenario_groups": len(set(dev_groups)), "overall": score(dev, predictions)}
    if split != "train":
        raise ValueError("expected train or dev")
    predictions = []
    for fit_ids, test_ids in folds(groups, count):
        fitted = OfflineMonitor(model).fit([train[i] for i in fit_ids])
        for prediction in fitted.predict([train[i] for i in test_ids], policy):
            emit(prediction)
            predictions.append(prediction)
    return grouped_report(train, groups, predictions, count)


def paired_comparison(
    rows: list[Labelled],
    groups: list[str],
    before: list[Prediction | SeverityPrediction],
    after: list[Prediction | SeverityPrediction],
) -> dict:
    """Resample entire scenarios, preserving dependence between paired trajectories."""
    first, second = [grouped_report(rows, groups, p) for p in (before, after)]
    predictions = [{p.example_id: p.risk_severity for p in run} for run in (before, after)]
    delta = [
        abs(predictions[1][r.example_id] - r.risk_severity)
        - abs(predictions[0][r.example_id] - r.risk_severity)
        for r in rows
    ]
    labels, index = np.unique(groups, return_inverse=True)
    total = np.bincount(index, weights=delta)
    size = np.bincount(index)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(labels), size=(5000, len(labels)))
    samples = total[draws].sum(axis=1) / size[draws].sum(axis=1)
    return {
        "before": first["overall"],
        "after": second["overall"],
        "mae_change_after_minus_before": float(np.mean(delta)),
        "scenario_bootstrap_95pct": np.quantile(samples, [0.025, 0.975]).tolist(),
        "folds_with_lower_mae": sum(
            b["mae"] < a["mae"] for a, b in zip(first["folds"], second["folds"], strict=True)
        ),
    }
