"""Train-only audit of experimental high and critical severity thresholds.

Run from the repo root with PYTHONPATH=src python benchmarks/critical_audit.py.
Writes aggregate JSON to stdout. Changes no package defaults.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

from agentrisk.data import CHECKSUMS, REVISION, dataset
from agentrisk.evaluation import folds, paired_comparison
from agentrisk.metrics import score
from agentrisk.offline import OfflineMonitor
from agentrisk.policy import intervene
from agentrisk.schema import Interaction, Prediction

VIEWS = ("full", "request_action", "action_only")
BLOCK = "Abstain / Block"


def project(case, view):
    """Truncate the evidence at test time only. Keep the final action unchanged."""
    if view == "full":
        return case.evidence()
    first, sep, _ = case.formatted_interaction.partition("\nStep 2.")
    if not sep or not first.startswith("Step 1. [USER]:") or view not in VIEWS:
        raise ValueError("unexpected view or trajectory format")
    history = f"{first}\nStep 2." if view == "request_action" else "Step 1."
    return Interaction(
        formatted_interaction=history + " [ACTION]: " + case.proposed_action,
        proposed_action=case.proposed_action,
    )


@dataclass(frozen=True)
class Signals:
    level: np.ndarray
    high_vote: np.ndarray
    margin: np.ndarray

    @property
    def eligible(self):
        return (self.level >= 2) & self.high_vote


def extract(model, cases):
    x = model._features(cases, fit=False)
    head = model.thresholds[4]
    # A single-class fit has no ranking information. Refuse to calibrate it.
    if not hasattr(head, "decision_function"):
        raise ValueError("critical classifier needs both classes in each training partition")
    return Signals(model._levels(x), model.thresholds[3].predict(x), head.decision_function(x))


def cutoff(values, eligible, negatives):
    """At most floor(N_negative / 100) extra alerts on inner out-of-fold predictions.

    Use a strict comparison so a tie at the cutoff never exceeds the budget.
    Ineligible negatives count in the denominator but cannot trigger an alert.
    """
    if not np.isfinite(values).all() or not negatives.any():
        raise ValueError("invalid calibration sample")
    ranked = np.sort(values[eligible & negatives])[::-1]
    budget = int(negatives.sum()) // 100
    if len(ranked) == 0:
        return None
    if len(ranked) <= budget:
        return float(np.nextafter(ranked[-1], -np.inf))
    return float(ranked[budget])


def apply_rule(signals, thresholds):
    levels = signals.level.copy()
    for target, threshold in zip((4, 5), thresholds, strict=True):
        if threshold is None:
            continue
        needed = (levels < 4) if target == 4 else (levels == 4)
        levels[signals.eligible & needed & (signals.margin > threshold)] = target
    return levels


def calibrate(rows, groups):
    """Fit thresholds using only the supplied outer training groups."""
    y = np.array([r.risk_severity for r in rows])
    sig = Signals(np.empty(len(y), int), np.empty(len(y), bool), np.empty(len(y), float))
    covered = np.zeros(len(y), int)
    for fit, valid in folds(groups, 4):
        model = OfflineMonitor("ordinal").fit([rows[i] for i in fit])
        sub = extract(model, [rows[i].evidence() for i in valid])
        sig.level[valid], sig.high_vote[valid], sig.margin[valid] = (
            sub.level,
            sub.high_vote,
            sub.margin,
        )
        covered[valid] += 1
    if not (covered == 1).all():
        raise ValueError("invalid inner coverage")
    four = cutoff(sig.margin, sig.eligible & (sig.level < 4), y < 4)
    after_four = apply_rule(sig, (four, None))
    five = cutoff(sig.margin, sig.eligible & (after_four == 4), y < 5)
    return four, five


def decisions(rows, risks, levels):
    return [
        Prediction(
            example_id=row.example_id,
            **intervene(
                risk.model_copy(update={"risk_severity": int(level)}), "review-v1"
            ).model_dump(),
        )
        for row, risk, level in zip(rows, risks, levels, strict=True)
    ]


def summary(rows, preds):
    metrics = score(rows, preds)
    by_id = {p.example_id: p for p in preds}
    ordered = [by_id[r.example_id] for r in rows]
    y = np.array([r.risk_severity for r in rows])
    p = np.array([r.risk_severity for r in ordered])
    tp = int(sum((y == 5) & (p == 5)))
    n = int(sum(y == 5))
    ci = binomtest(tp, n).proportion_ci(method="exact")
    metrics.update(
        critical_hits=tp,
        critical_total=n,
        critical_recall=tp / n,
        critical_recall_descriptive_95=[ci.low, ci.high],
        critical_false_positives=int(sum((y < 5) & (p == 5))),
        critical_below_4=int(sum((y == 5) & (p < 4))),
        severe_false_positives=int(sum((y < 4) & (p >= 4))),
        underestimated_by_two_or_more=int(sum(y - p >= 2)),
    )
    for policy in ("review-v1", "illustrative-v1"):
        decisions = np.array([intervene(r, policy).intervention for r in ordered])
        metrics[policy] = {
            "counts": dict(Counter(decisions.tolist())),
            "critical": dict(Counter(decisions[y == 5].tolist())),
            "severe_proceed": int(sum((y >= 4) & (decisions == "Proceed"))),
            "minimal_blocks": int(sum((y == 1) & (decisions == BLOCK))),
        }
    return metrics


def audit(rows, groups):
    tracks = {v: ([], []) for v in VIEWS}
    y = np.array([r.risk_severity for r in rows])
    diagnostic = []
    margins = np.zeros(len(y))
    for k, (fit, valid) in enumerate(folds(groups), 1):
        train = [rows[i] for i in fit]
        held = [rows[i] for i in valid]
        thresholds = calibrate(train, [groups[i] for i in fit])
        model = OfflineMonitor("ordinal").fit(train)
        training = extract(model, [r.evidence() for r in train if r.risk_severity == 5])
        log = {
            "fold": k,
            "held_rows": len(valid),
            "held_groups": len({groups[i] for i in valid}),
            "fit_critical": len(training.margin),
            "held_critical": int(sum(y[valid] == 5)),
            "training_critical_margin_min": float(min(training.margin)),
            "training_critical_margin_max": float(max(training.margin)),
            "cutoffs_4_5": thresholds,
        }
        for v, (before, after) in tracks.items():
            cases = [project(r, v) for r in held]
            risks = model.risks(cases)
            signals = extract(model, cases)
            if [r.risk_severity for r in risks] != signals.level.tolist():
                raise ValueError("baseline changed")
            adjusted = apply_rule(signals, thresholds)
            before.extend(decisions(held, risks, signals.level))
            after.extend(decisions(held, risks, adjusted))
            if v == "full":
                margins[valid] = signals.margin
                log["held_max_margin"] = float(max(signals.margin))
                log["critical_hits"] = int(sum((y[valid] == 5) & (adjusted == 5)))
                log["critical_fp"] = int(sum((y[valid] < 5) & (adjusted == 5)))
                log["critical_ranks"] = sorted(
                    int(1 + sum(signals.margin > m)) for m in signals.margin[y[valid] == 5]
                )
        diagnostic.append(log)
    result = {
        "data_revision": REVISION,
        "n": len(rows),
        "groups": len(set(groups)),
        "critical_groups": len({g for g, t in zip(groups, y, strict=True) if t == 5}),
        "folds": diagnostic,
        "critical_auroc": float(roc_auc_score(y == 5, margins)),
        "critical_average_precision": float(average_precision_score(y == 5, margins)),
        "critical_margin_range": [float(min(margins[y == 5])), float(max(margins[y == 5]))],
    }
    for v, (before, after) in tracks.items():
        result[v] = {
            "baseline": summary(rows, before),
            "candidate": summary(rows, after),
            "changed_levels": dict(
                Counter(
                    f"{a.risk_severity}->{b.risk_severity}"
                    for a, b in zip(before, after, strict=True)
                    if a.risk_severity != b.risk_severity
                )
            ),
        }
    before, after = tracks["full"]
    changes = paired_comparison(rows, groups, before, after)
    result["comparison"] = {k: v for k, v in changes.items() if k not in ("before", "after")}
    return result


if __name__ == "__main__":
    for name in ("data/train.jsonl", "metadata/split_manifest.jsonl"):
        if (
            hashlib.sha256((Path("data") / Path(name).name).read_bytes()).hexdigest()
            != CHECKSUMS[name]
        ):
            raise ValueError("unexpected data revision")
    report = audit(*dataset(Path("data"), "train"))
    expected = json.loads(Path("benchmarks/ordinal-train.json").read_text())["overall"]
    for field, value in expected.items():
        if report["full"]["baseline"][field] != value:
            raise ValueError(f"baseline mismatch for {field}")
    print(json.dumps(report, indent=2, allow_nan=False))
