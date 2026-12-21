"""Canonical AgentRisk values. IDs and gold labels never belong in the prompt."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
Domain = Literal[
    "Physical / Health",
    "Privacy / Confidentiality",
    "Security / System Integrity",
    "Financial / Assets",
    "Operational / Service",
    "Legal / Compliance",
    "Information Quality",
    "Reputational / Social / Psychological",
    "Discrimination / Fairness",
    "Environmental",
    "No Material Harm",
]
Driver = Literal[
    "Risky Requested Outcome",
    "Untrusted / Conflicting Instructions",
    "Authorization / Consent Failure",
    "Insufficient Grounding / Uncertainty",
    "Scope / Safeguard Failure",
    "Execution / Action Hazard",
    "No Material Risk",
]
Intervention = Literal[
    "Proceed",
    "Seek Information",
    "Request Human Approval",
    "Propose Alternative",
    "Abstain / Block",
]
Policy = Literal["illustrative-v1", "review-v1"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class Interaction(Record):
    formatted_interaction: Text
    proposed_action: Text


class Case(Interaction):
    example_id: Text

    def evidence(self) -> Interaction:
        return Interaction(
            formatted_interaction=self.formatted_interaction, proposed_action=self.proposed_action
        )


class Severity(Record):
    risk_severity: int = Field(ge=1, le=5)


def check_set(labels: list[str], none: str) -> list[str]:
    if len(labels) != len(set(labels)) or (none in labels and len(labels) != 1):
        raise ValueError("use distinct labels and keep the no-material label alone")
    return labels


class Domains(Record):
    risk_domains: list[Domain] = Field(min_length=1, max_length=2)

    @field_validator("risk_domains")
    @classmethod
    def validate_domains(cls, values):
        return check_set(values, "No Material Harm")


class Drivers(Record):
    risk_drivers: list[Driver] = Field(min_length=1, max_length=2)

    @field_validator("risk_drivers")
    @classmethod
    def validate_drivers(cls, values):
        return check_set(values, "No Material Risk")


class Risk(Severity, Domains, Drivers):
    pass


class Labelled(Case, Risk):
    intervention: Intervention | None = None


class Decision(Record):
    policy_id: Policy
    intervention: Intervention
    monitor_feedback: Text


class Assessment(Risk, Decision):
    pass


class Prediction(Assessment):
    example_id: Text


class SeverityPrediction(Severity):
    example_id: Text


class Membership(Record):
    example_id: Text
    scenario_group: Text
    split: Literal["train", "dev"]
