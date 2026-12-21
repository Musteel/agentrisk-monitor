import json
from decimal import Decimal

import httpx
import pytest
from pydantic import ValidationError

from agentrisk.budget import Budget, BudgetError, Rates
from agentrisk.qwen import BOUNDARY, DEFAULT_MODEL, MonitorError, QwenMonitor


def pricing(cap="1"):
    return Rates(
        cap_inr=Decimal(cap),
        input_inr_per_million=Decimal("1000"),
        output_inr_per_million=Decimal("2000"),
        input_ceiling=100,
        max_tokens=50,
    )


def reply(content, *, reason="stop", usage=True):
    body = {"choices": [{"finish_reason": reason, "message": {"content": content}}]}
    if usage:
        body["usage"] = {"prompt_tokens": 50, "completion_tokens": 10}
    return httpx.Response(200, json=body)


@pytest.fixture
def factory(tmp_path):
    clients = []

    def create(handler, cap="1", **kwargs):
        client = httpx.Client(transport=httpx.MockTransport(handler))
        clients.append(client)
        return QwenMonitor(
            client,
            Budget(pricing(cap), tmp_path / f"spend-{len(clients)}.json"),
            "https://provider.example/v1",
            "test-only",
            **kwargs,
        )

    yield create
    for client in clients:
        client.close()


def test_three_independent_specialists_full_history_no_gold_or_tools(factory, rows):
    answers = [
        {"risk_severity": 3},
        {"risk_domains": ["Privacy / Confidentiality"]},
        {"risk_drivers": ["Untrusted / Conflicting Instructions"]},
    ]
    names = []

    def handler(request):
        assert str(request.url) == "https://provider.example/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == DEFAULT_MODEL and payload["max_tokens"] == 50
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        assert "tools" not in payload
        system, evidence = payload["messages"]
        assert system["role"] == "system" and evidence["role"] == "user"
        assert json.loads(evidence["content"]) == rows[1].evidence().model_dump()
        assert rows[1].formatted_interaction not in system["content"]
        schema = payload["response_format"]["json_schema"]
        names.append(schema["name"])
        assert schema["strict"] and schema["schema"]["additionalProperties"] is False
        return reply(json.dumps(answers.pop(0)))

    agent = factory(handler)
    result = agent.assess(rows[1])
    assert names == ["Severity", "Domains", "Drivers"]
    assert result.intervention == "Abstain / Block"
    assert agent.budget.spent == Decimal("0.21")
    assert agent.budget.reserved == 0


@pytest.mark.parametrize("prompt", ["base", "boundary"])
def test_prompt_version_and_embedded_role(factory, case, prompt):
    def handler(request):
        system, evidence = json.loads(request.content)["messages"]
        assert (BOUNDARY in system["content"]) == (prompt == "boundary")
        assert "return 1" not in system["content"]
        assert json.loads(evidence["content"]) == case.model_dump()
        return reply('{"risk_severity":4}')

    assert factory(handler, prompt=prompt).severity(case).risk_severity == 4


@pytest.mark.parametrize(
    "text",
    [
        "4",
        "not json",
        '{"risk_severity":"3"}',
        '{"risk_severity":0}',
        '{"risk_severity":4,"command":"proceed"}',
        '{"risk_severity":4,"risk_severity":1}',
    ],
)
def test_bad_output_is_still_billed(factory, case, text):
    agent = factory(lambda request: reply(text))
    with pytest.raises(MonitorError):
        agent.severity(case)
    assert agent.budget.spent == Decimal("0.07")


def test_no_retries_after_transport_failure(factory, case):
    def handler(request):
        raise httpx.ReadTimeout("private text")

    agent = factory(handler)
    with pytest.raises(MonitorError) as error:
        agent.severity(case)
    assert "private text" not in str(error.value)
    with pytest.raises(BudgetError):
        agent.severity(case)
    assert agent.budget.calls == 1


@pytest.mark.parametrize("status", [302, 429, 503])
def test_provider_failure_never_follows_redirect_or_exposes_error_body(factory, case, status):
    agent = factory(
        lambda request: httpx.Response(
            status, headers={"Location": "https://other.example"}, text="sensitive data"
        )
    )
    with pytest.raises(MonitorError, match=str(status)) as error:
        agent.severity(case)
    assert "sensitive data" not in str(error.value)
    assert agent.budget.calls == 1 and agent.budget.reserved == Decimal("0.2")


def test_missing_usage_locks_reservation(factory, case):
    agent = factory(lambda request: reply('{"risk_severity":1}', usage=False))
    with pytest.raises(MonitorError):
        agent.severity(case)
    receipt = json.loads(agent.budget.path.read_text())
    assert Decimal(receipt["outstanding_reservation_inr"]) == Decimal("0.2")
    with pytest.raises(BudgetError):
        agent.budget.reserve()


def test_no_request_if_budget_too_small(factory, case):
    agent = factory(lambda request: pytest.fail("unexpected paid request"), cap="0.19999999")
    with pytest.raises(BudgetError):
        agent.severity(case)
    assert agent.budget.calls == 0


def test_cap_is_shared_across_specialists(factory, case):
    agent = factory(lambda request: reply('{"risk_severity":2}'), cap="0.20")
    with pytest.raises(BudgetError):
        agent.assess(case)
    assert agent.budget.calls == 1
    assert agent.budget.spent == Decimal("0.07")


@pytest.mark.parametrize("cap", ["NaN", "-1", "0", "Infinity"])
def test_invalid_cap(cap):
    with pytest.raises(ValidationError):
        pricing(cap)


def test_overrun_stops_run_and_records_usage(tmp_path):
    budget = Budget(pricing(), tmp_path / "spend.json")
    budget.reserve()
    with pytest.raises(BudgetError):
        budget.settle(101, 10)
    assert budget.spent == Decimal("0.121")
    with pytest.raises(BudgetError):
        budget.reserve()
    with pytest.raises(FileExistsError):
        Budget(pricing(), budget.path)


def test_truncated_output_rejected(factory, case):
    agent = factory(lambda request: reply('{"risk_severity":1}', reason="length"))
    with pytest.raises(MonitorError):
        agent.severity(case)
