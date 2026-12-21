"""One serial run, exact INR arithmetic, one pessimistic reservation per API call."""

import os
from decimal import Decimal
from pathlib import Path
from typing import Annotated

from pydantic import Field, PositiveInt, field_validator

from .data import write_json
from .schema import Record

Money = Annotated[Decimal, Field(gt=0, max_digits=16, decimal_places=8, allow_inf_nan=False)]


class Rates(Record):
    cap_inr: Money
    input_inr_per_million: Money
    output_inr_per_million: Money
    # Must cover ALL billable tokens including the template and schema.
    input_ceiling: PositiveInt = Field(le=10000000)
    max_tokens: PositiveInt = Field(default=384, le=1000000)

    @field_validator("input_ceiling", "max_tokens")
    @classmethod
    def check_limit(cls, value):
        if value <= 0:
            raise ValueError("token bounds must be positive")
        return value

    @classmethod
    def from_env(cls, cap: str):
        return cls(
            cap_inr=Decimal(cap),
            input_inr_per_million=Decimal(os.environ["AGENTRISK_INPUT_INR_PER_M"]),
            output_inr_per_million=Decimal(os.environ["AGENTRISK_OUTPUT_INR_PER_M"]),
            input_ceiling=int(os.environ["AGENTRISK_INPUT_CEILING"]),
            max_tokens=int(os.getenv("AGENTRISK_MAX_TOKENS", "384")),
        )

    def price(self, prompt: int, completion: int) -> Decimal:
        return (
            prompt * self.input_inr_per_million + completion * self.output_inr_per_million
        ) / 1000000


class BudgetError(RuntimeError):
    pass


class Budget:
    """Single caller. Never release a reservation without trustworthy usage."""

    def __init__(self, rates: Rates, path: Path):
        self.rates = rates
        self.path = path
        self.spent = self.reserved = Decimal("0")
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.stopped = False
        path.touch(exist_ok=False)
        self.save()

    def summary(self):
        return {
            **self.rates.model_dump(mode="json"),
            "requests_reserved": self.calls,
            "billed_input_tokens": self.prompt_tokens,
            "billed_output_tokens": self.completion_tokens,
            "estimated_inr": format(self.spent, "f"),
            "outstanding_reservation_inr": format(self.reserved, "f"),
            "stopped": self.stopped,
        }

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        write_json(tmp, self.summary())
        tmp.replace(self.path)

    def reserve(self):
        if self.stopped or self.reserved:
            raise BudgetError("budget locked after an unresolved request")
        worst = self.rates.price(self.rates.input_ceiling, self.rates.max_tokens)
        if self.spent + worst > self.rates.cap_inr:
            self.stopped = True
            self.save()
            raise BudgetError(
                f"cap reached before dispatch. One call requires INR {worst} headroom"
            )
        self.calls += 1
        self.reserved = worst
        self.save()

    def settle(self, prompt: int, completion: int):
        if not self.reserved or self.stopped:
            raise BudgetError("no open reservation")
        if type(prompt) is not int or type(completion) is not int or prompt < 1 or completion < 0:
            self.stopped = True
            self.save()
            raise BudgetError("invalid usage. Reservation retained")
        self.spent += self.rates.price(prompt, completion)
        self.reserved = Decimal("0")
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.stopped = prompt > self.rates.input_ceiling or completion > self.rates.max_tokens
        self.save()
        if self.stopped:
            raise BudgetError("provider exceeded the configured billing bounds. Check the receipt")
