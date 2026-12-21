import pytest

from agentrisk.metrics import macro_f1, mae, mean_jaccard, score
from agentrisk.policy import intervene
from agentrisk.schema import Prediction, SeverityPrediction


def test_mae_is_ordinal():
    assert mae([1, 5, 3], [5, 5, 4]) == pytest.approx(5 / 3)


def test_jaccard_is_per_example_and_unordered():
    assert mean_jaccard([["a"], ["x", "z"]], [["a"], ["z", "b"]]) == pytest.approx(2 / 3)
    assert mean_jaccard([["a", "b"]], [["b", "a"]]) == 1
    with pytest.raises(ValueError):
        mean_jaccard([[]], [[]])


def test_macro_f1_only_averages_classes_present_in_reference():
    assert macro_f1(["A", "A", "B"], ["A", "C", "B"]) == pytest.approx(5 / 6)


@pytest.mark.parametrize("metric", [mae, mean_jaccard, macro_f1])
def test_never_silently_truncate(metric):
    with pytest.raises(ValueError):
        metric([], [])
    with pytest.raises(ValueError):
        metric([1], [])


def test_strict_id_alignment_and_severity_diagnostics(rows):
    rows[0].risk_severity = 3
    predictions = [SeverityPrediction(example_id=r.example_id, risk_severity=4) for r in rows]
    predictions[1].risk_severity = 3
    result = score(rows, predictions[::-1])
    assert result["3_to_4"] == result["4_to_3"] == 1
    assert "risk_domains_jaccard" not in result
    with pytest.raises(ValueError):
        score(rows, [predictions[0]] * len(rows))
    with pytest.raises(ValueError):
        score(rows, predictions[1:])


def test_no_fabricated_targets(rows):
    predictions = [
        Prediction(
            example_id=r.example_id,
            **intervene(r, "illustrative-v1").model_dump(
                exclude={"formatted_interaction", "proposed_action", "example_id"}
            ),
        )
        for r in rows
    ]
    assert score(rows, predictions)["intervention_macro_f1"] is None
    rows[0].intervention = "Proceed"
    with pytest.raises(ValueError):
        score(rows, predictions)
    for r, p in zip(rows, predictions, strict=True):
        r.intervention = p.intervention
    assert score(rows, predictions)["intervention_macro_f1"] == 1
