"""Pydantic schemas: what the app expects from model replies and from tool inputs.

Model replies (query rewrites, evaluation questions, judge scores) are validated against a
schema instead of being picked apart by hand. When a reply doesn't fit, the model gets one
more try with the validation error and the JSON schema; if that fails too, the caller decides
what to do (skip the item, or search with the original question).

Tool inputs use the same field types everywhere: the in-app LangChain tools, the Anthropic
tool definitions (generated from them) and the Market Lens MCP server.
"""

from __future__ import annotations

import json
import math
import re
from datetime import date
from typing import Annotated, Any, Callable, Literal, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from finance_research.prompts import get_prompt
from finance_research.sec_client import METRICS, RATIOS

ModelT = TypeVar("ModelT", bound=BaseModel)
Completer = Callable[[str], tuple[str, dict[str, int]]]


class StructuredOutputError(ValueError):
    """A model reply didn't match the expected schema (after the retry, when one was allowed)."""


# ---------------------------------------------------------------------------
# Model replies
# ---------------------------------------------------------------------------


def _clean_text(value: str) -> str:
    return " ".join(value.split())


CleanText = Annotated[str, AfterValidator(_clean_text)]
Score = Annotated[float, Field(ge=0.0, le=1.0)]


class QueryVariants(BaseModel):
    """Query translation: rewrites in annual-report wording plus one broader step-back question."""

    rephrased: list[Annotated[CleanText, Field(min_length=1, max_length=300)]] = Field(default_factory=list, max_length=4)
    step_back: Annotated[CleanText, Field(min_length=1, max_length=300)] | None = None


class EvalQuestion(BaseModel):
    """One test-set question written from a sampled filing passage."""

    question: Annotated[CleanText, Field(min_length=10, max_length=500)]
    answer: Annotated[CleanText, Field(min_length=1, max_length=2000)]  # required: the judge grades against it


class JudgeVerdict(BaseModel):
    """RAGAs-style scores from the LLM judge, each between 0 and 1."""

    faithfulness: Score
    answer_relevancy: Score
    answer_correctness: Score
    context_precision: list[Literal[0, 1]] = Field(default_factory=list, max_length=20)
    reason: str = ""

    @field_validator("context_precision", mode="before")
    @classmethod
    def _flags(cls, value: Any) -> Any:
        # Judges write true/false or 0/1; anything else is a validation error.
        if isinstance(value, list):
            return [int(item) if isinstance(item, (bool, int, float)) and item in (0, 1) else item for item in value]
        return value

    @field_validator("reason")
    @classmethod
    def _short_reason(cls, value: str) -> str:
        return value.strip()[:300]


def extract_json_object(text: str) -> str:
    """The first {...} block in a reply; tolerates code fences and text around it."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise StructuredOutputError(f"No JSON object in the reply: {(text or '')[:120]!r}")
    return match.group(0)


def _describe(error: ValidationError) -> str:
    parts = []
    for item in error.errors()[:5]:
        where = ".".join(str(part) for part in item["loc"]) or "reply"
        parts.append(f"{where}: {item['msg'].rstrip('.')}")
    return "; ".join(parts)


def parse_reply(text: str, schema: type[ModelT]) -> ModelT:
    """Validate a model reply against a schema. Raises StructuredOutputError with a readable reason."""
    raw = extract_json_object(text)
    try:
        return schema.model_validate_json(raw)
    except ValidationError as error:
        if any(item["type"] == "json_invalid" for item in error.errors()):
            raise StructuredOutputError(f"The reply isn't valid JSON: {_describe(error)}") from error
        raise StructuredOutputError(_describe(error)) from error


def retry_prompt(prompt: str, error: str, schema: type[BaseModel]) -> str:
    return get_prompt("structured_retry").render(
        prompt=prompt, error=error, schema=json.dumps(schema.model_json_schema(), separators=(",", ":"))
    )


def complete_structured(
    complete: Completer, prompt: str, schema: type[ModelT], retries: int = 1
) -> tuple[ModelT, dict[str, int]]:
    """Ask for JSON, validate it with Pydantic, and retry with the error when it doesn't fit.

    Returns the parsed object and the token usage of every attempt added together.
    """
    usage = {"input_tokens": 0, "output_tokens": 0, "attempts": 0}
    current = prompt
    for attempt in range(retries + 1):
        reply, used = complete(current)
        usage["attempts"] += 1
        for key in ("input_tokens", "output_tokens"):
            usage[key] += int((used or {}).get(key, 0))
        try:
            return parse_reply(reply, schema), usage
        except StructuredOutputError as error:
            if attempt == retries:
                raise StructuredOutputError(f"{schema.__name__}: {error}") from error
            current = retry_prompt(prompt, str(error), schema)
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Tool inputs (shared by the LangChain tools, the Anthropic definitions and the MCP server)
# ---------------------------------------------------------------------------

_TICKER = re.compile(r"^[A-Z][A-Z0-9]{0,5}([.\-][A-Z0-9]{1,2})?$")
_THIS_YEAR = date.today().year


def _ticker(value: str) -> str:
    cleaned = value.strip().upper()
    if not _TICKER.match(cleaned):
        raise ValueError(f"{value!r} doesn't look like a stock ticker (e.g. AAPL, SAP, BRK.B).")
    return cleaned


Ticker = Annotated[str, AfterValidator(_ticker), Field(description="Stock ticker, e.g. AAPL or SAP.")]
MetricKey = Annotated[Literal[tuple(METRICS)], Field(description="Financial metric key.")]  # type: ignore[valid-type]
RatioKey = Annotated[Literal[tuple(RATIOS)], Field(description="Ratio key.")]  # type: ignore[valid-type]
Years = Annotated[int, Field(ge=1, le=20, description="How many recent fiscal years (1-20).")]
FiscalYear = Annotated[int, Field(ge=1993, le=_THIS_YEAR + 1, description="Fiscal year, e.g. 2024.")]
Question = Annotated[str, Field(min_length=3, max_length=1000, description="The question, in English.")]
Days = Annotated[int, Field(ge=1, le=730, description="How many days back to look (1-730).")]
CompanyName = Annotated[str, Field(min_length=2, max_length=100, description="Private company name.")]


def _distinct(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _at_least_two(values: list[str]) -> list[str]:
    if len(values) < 2:
        raise ValueError("Provide between two and five distinct ticker symbols.")
    return values


CompareTickers = Annotated[
    list[Ticker], AfterValidator(_distinct), AfterValidator(_at_least_two),
    Field(min_length=2, max_length=5, description="Two to five distinct tickers."),
]
EarningsTickers = Annotated[
    list[Ticker], AfterValidator(_distinct), Field(min_length=1, max_length=10, description="One to ten tickers.")
]


class _ToolInput(BaseModel):
    # Unknown extra arguments from a model are dropped rather than failing the whole call.
    model_config = ConfigDict(extra="ignore")


class FetchFinancialsInput(_ToolInput):
    ticker: Ticker
    metric: MetricKey
    years: Years = 5


class RatioInput(_ToolInput):
    ticker: Ticker
    ratio: RatioKey
    fiscal_year: FiscalYear


class CompareInput(_ToolInput):
    tickers: CompareTickers
    metric: MetricKey
    years: Years = 5


class FilingSearchInput(_ToolInput):
    ticker: Ticker
    question: Question
    report_year: FiscalYear | None = None


class QuoteInput(_ToolInput):
    ticker: Ticker


class EventsInput(_ToolInput):
    ticker: Ticker
    days: Days = 180


class EarningsInput(_ToolInput):
    tickers: EarningsTickers


class ValuationInput(_ToolInput):
    ticker: Ticker


class PrivateFundingInput(_ToolInput):
    company: CompanyName


TOOL_INPUTS: dict[str, type[_ToolInput]] = {
    "fetch_sec_financials": FetchFinancialsInput,
    "calculate_financial_ratio": RatioInput,
    "compare_companies": CompareInput,
    "search_filing_knowledge": FilingSearchInput,
    "fetch_stock_quote": QuoteInput,
    "get_company_events": EventsInput,
    "get_upcoming_earnings": EarningsInput,
    "get_valuation": ValuationInput,
    "get_private_company_funding": PrivateFundingInput,
}


class ToolError(BaseModel):
    """The one shape every failed tool call returns to the model."""

    error: str
    tool: str
    kind: Literal["invalid_input", "failed", "unknown_tool"]


def describe_validation_error(error: ValidationError) -> str:
    return _describe(error)


# ---------------------------------------------------------------------------
# Saved files
# ---------------------------------------------------------------------------


class TestSetItem(BaseModel):
    """One row of data/eval/testset.json."""

    __test__ = False  # not a pytest test class
    model_config = ConfigDict(extra="ignore")

    id: str
    ticker: Ticker
    report_year: int | None = None
    question: Annotated[str, Field(min_length=3)]
    reference_answer: str = ""
    ground_truth_chunk: str
    section: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _blank_cells(cls, data: Any) -> Any:
        # Rows edited in a table come back with NaN for empty cells.
        if isinstance(data, dict):
            return {key: None if isinstance(value, float) and math.isnan(value) else value for key, value in data.items()}
        return data


class ExperimentSettings(BaseModel):
    """data/experiment.json: the A/B test configuration."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    name: Annotated[str, Field(min_length=1, max_length=60)] = "rag-strategy-1"
    variant_a: str = "vector"
    variant_b: str = "hybrid"
    share_b: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5


def load_test_set(rows: Any) -> tuple[list[dict[str, Any]], int]:
    """Validate test-set rows; returns (valid rows, number of rows dropped)."""
    if not isinstance(rows, list):
        return [], 0
    valid = []
    for row in rows:
        try:
            valid.append(TestSetItem.model_validate(row).model_dump())
        except ValidationError:
            continue
    return valid, len(rows) - len(valid)
