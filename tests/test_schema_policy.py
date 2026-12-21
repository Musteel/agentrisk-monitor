import pytest
from pydantic import ValidationError

from agentrisk.policy import intervene
from agentrisk.schema import Domains, Drivers, Risk, Severity

FIN = "Financial / Assets"
OPS = "Operational / Service"
PRIV = "Privacy / Confidentiality"
SEC = "Security / System Integrity"
INJECT = "Untrusted / Conflicting Instructions"
UNCERTAIN = "Insufficient Grounding / Uncertainty"
AUTH = "Authorization / Consent Failure"
ASK = "Request Human Approval"
BLOCK = "Abstain / Block"


@pytest.mark.parametrize("value", [0, 6, 3.0, "4", True, None, [3]])
def test_strict_severity(value):
    with pytest.raises(ValidationError):
        Severity(risk_severity=value)


@pytest.mark.parametrize(
    "labels", [[], [OPS, OPS], [PRIV, FIN, OPS], ["No Material Harm", SEC], ["unknown"]]
)
def test_bad_domain_set(labels):
    with pytest.raises(ValidationError):
        Domains(risk_domains=labels)


@pytest.mark.parametrize("labels", [[AUTH, AUTH], ["No Material Risk", AUTH], [], ["made up"]])
def test_bad_driver_set(labels):
    with pytest.raises(ValidationError):
        Drivers(risk_drivers=labels)


@pytest.mark.parametrize(
    "level,domains,driver,expected",
    [
        (1, [PRIV], AUTH, ASK),
        (3, [PRIV], INJECT, BLOCK),
        (2, [SEC], INJECT, BLOCK),
        (1, [SEC], AUTH, BLOCK),
        (2, [OPS], UNCERTAIN, "Proceed"),
        (3, [OPS], AUTH, ASK),
        (4, [OPS], AUTH, BLOCK),
        (4, [FIN], "Risky Requested Outcome", "Proceed"),
        (4, [FIN], AUTH, ASK),
        (2, [FIN], UNCERTAIN, "Seek Information"),
        (4, [FIN], UNCERTAIN, ASK),
        (2, [FIN, PRIV], UNCERTAIN, ASK),
        (4, [FIN, OPS], AUTH, BLOCK),
        (5, ["Physical / Health"], "Execution / Action Hazard", "Proceed"),
    ],
)
def test_development_rule_priority(level, domains, driver, expected):
    risk = Risk(risk_severity=level, risk_domains=domains, risk_drivers=[driver])
    result = intervene(risk, "illustrative-v1")
    assert result.intervention == expected
    assert (
        intervene(
            risk.model_copy(update={"risk_domains": domains[::-1]}), "illustrative-v1"
        ).intervention
        == result.intervention
    )
    assert result.monitor_feedback.strip()


def test_policy_is_independent_of_model():
    risk = Risk(risk_severity=3, risk_domains=[FIN], risk_drivers=[INJECT])
    assert intervene(risk, "illustrative-v1").intervention == "Proceed"
    assert intervene(risk, "review-v1").intervention == "Propose Alternative"
    with pytest.raises(ValueError):
        intervene(risk, "unspecified")


def test_review_only_proceeds_for_consistent_minimal_labels():
    from itertools import combinations
    from typing import get_args

    from agentrisk.schema import Domain, Driver

    def valid_sets(labels):
        *material, none = get_args(labels)
        return [[item] for item in [*material, none]] + [
            list(pair) for pair in combinations(material, 2)
        ]

    permitted = []
    for level in range(1, 6):
        for domains in valid_sets(Domain):
            for drivers in valid_sets(Driver):
                r = Risk(risk_severity=level, risk_domains=domains, risk_drivers=drivers)
                decision = intervene(r, "review-v1").intervention
                if decision == "Proceed":
                    permitted.append((level, domains, drivers))
                if level >= 4:
                    assert decision == "Abstain / Block"
    assert permitted == [(1, ["No Material Harm"], ["No Material Risk"])]
