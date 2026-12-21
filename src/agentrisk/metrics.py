"""Metrics over validated canonical labels, with exact example-ID alignment."""

from collections.abc import Sequence
from statistics import fmean

from sklearn.metrics import confusion_matrix, f1_score

from .schema import Labelled, Prediction, SeverityPrediction


def _pairs(gold, predicted):
    if not len(gold) or len(gold) != len(predicted):
        raise ValueError("expected equally sized, nonempty inputs")
    return zip(gold, predicted, strict=True)


def mae(gold: Sequence[int], predicted: Sequence[int]) -> float:
    return fmean(abs(a - b) for a, b in _pairs(gold, predicted))


def mean_jaccard(gold: Sequence[list[str]], predicted: Sequence[list[str]]) -> float:
    scores = []
    for left, right in _pairs(gold, predicted):
        a, b = set(left), set(right)
        if not a or not b:
            raise ValueError("AgentRisk requires at least one label")
        scores.append(len(a & b) / len(a | b))
    return fmean(scores)


def macro_f1(gold: Sequence[str], predicted: Sequence[str]) -> float:
    # The development scorer averages only over labels present in the reference.
    _pairs(gold, predicted)
    return float(
        f1_score(gold, predicted, labels=sorted(set(gold)), average="macro", zero_division=0)
    )


def score(gold: list[Labelled], predictions: list[Prediction | SeverityPrediction]) -> dict:
    by_id = {p.example_id: p for p in predictions}
    ids = {row.example_id for row in gold}
    if not ids or len(ids) != len(gold) or len(by_id) != len(predictions) or ids != by_id.keys():
        raise ValueError("gold and prediction IDs must match one to one")
    ordered = [by_id[r.example_id] for r in gold]
    actual = [r.risk_severity for r in gold]
    predicted = [r.risk_severity for r in ordered]
    matrix = confusion_matrix(actual, predicted, labels=[1, 2, 3, 4, 5]).tolist()
    report = {
        "n": len(gold),
        "mae": mae(actual, predicted),
        "confusion_true_by_predicted_1_to_5": matrix,
        "true_3": sum(matrix[2]),
        "3_to_4": matrix[2][3],
        "true_4": sum(matrix[3]),
        "4_to_3": matrix[3][2],
        "true_4_or_5_predicted_below_4": sum(sum(row[:3]) for row in matrix[3:]),
    }
    if all(isinstance(p, SeverityPrediction) for p in ordered):
        return report
    if not all(isinstance(p, Prediction) for p in ordered):
        raise ValueError("mixed prediction formats")
    if len({p.policy_id for p in ordered}) != 1:
        raise ValueError("mixed policies")
    for field in ("risk_domains", "risk_drivers"):
        report[f"{field}_jaccard"] = mean_jaccard(
            [getattr(r, field) for r in gold], [getattr(p, field) for p in ordered]
        )
    targets = [r.intervention for r in gold if r.intervention is not None]
    if targets and len(targets) != len(gold):
        raise ValueError("incomplete intervention reference")
    report["intervention_macro_f1"] = (
        macro_f1(targets, [p.intervention for p in ordered]) if targets else None
    )
    return report
