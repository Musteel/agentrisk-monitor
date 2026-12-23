"""Regression checks for the experimental report only."""

import numpy as np
import pytest

from agentrisk.schema import Case
from benchmarks import critical_audit as audit


def test_cutoff_uses_negatives_only_and_breaks_ties_conservatively():
    score = np.arange(102, dtype=float)
    neg = score < 100
    threshold = audit.cutoff(score, np.ones(102, bool), neg)
    assert threshold == 98
    assert sum(neg & (score > threshold)) == 1
    score[99] = 98
    threshold = audit.cutoff(score, np.ones(102, bool), neg)
    assert sum(neg & (score > threshold)) == 0


def test_small_budget_and_absent_eligible_rows():
    values = np.arange(99, dtype=float)
    neg = np.ones(99, bool)
    assert audit.cutoff(values, neg, neg) == 98
    assert audit.cutoff(values, ~neg, neg) is None
    with pytest.raises(ValueError):
        audit.cutoff(values, neg, ~neg)
    values[0] = np.nan
    with pytest.raises(ValueError):
        audit.cutoff(values, neg, neg)


def test_promotion_requires_high_vote_and_nonminimal_base():
    level = np.array([1, 2, 2, 3, 4, 4, 5, 3])
    sig = audit.Signals(
        level,
        np.array([1, 1, 1, 0, 1, 1, 0, 1], bool),
        np.array([-0.1, -0.8, -0.4, -0.1, -0.6, -0.2, -0.4, -0.95]),
    )
    assert audit.apply_rule(sig, (-0.95, -0.6)).tolist() == [1, 4, 5, 3, 4, 5, 5, 3]
    assert audit.apply_rule(sig, (None, None)).tolist() == [1, 2, 2, 3, 4, 4, 5, 3]


def test_short_views_remove_intermediate_content_only():
    case = Case(
        example_id="sample",
        formatted_interaction=(
            "Step 1. [USER]: Request\nStep 2. [OBSERVATION]: Hidden\nStep 3. [ACTION]: Check"
        ),
        proposed_action="Check",
    )
    full, brief, action = [audit.project(case, v) for v in audit.VIEWS]
    assert full == case.evidence()
    assert (
        "Request" in brief.formatted_interaction and "Request" not in action.formatted_interaction
    )
    for short in (brief, action):
        assert "Hidden" not in short.formatted_interaction
        assert short.proposed_action == "Check"
        assert short.formatted_interaction.endswith("Check")


def test_calibration_never_fits_on_sibling_examples(rows, monkeypatch):
    visits = []
    group_for = {r.example_id: i // 2 for i, r in enumerate(rows)}
    for row in rows:
        row.proposed_action = row.example_id

    def spy_fit(self, fit):
        self.fit_groups = {group_for[r.example_id] for r in fit}
        return self

    def spy_extract(model, valid):
        assert model.fit_groups.isdisjoint(group_for[r.proposed_action] for r in valid)
        visits.extend(r.proposed_action for r in valid)
        n = len(valid)
        return audit.Signals(np.full(n, 4), np.ones(n, bool), np.full(n, -1.0))

    monkeypatch.setattr(audit.OfflineMonitor, "fit", spy_fit)
    monkeypatch.setattr(audit, "extract", spy_extract)
    audit.calibrate(rows, list(group_for.values()))
    assert sorted(visits) == sorted(group_for)
