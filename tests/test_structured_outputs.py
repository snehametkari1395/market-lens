"""Prompt versioning, Pydantic structured outputs and tool-input validation."""

import json

import pytest
from pydantic import ValidationError

from finance_research import evaluation, tools
from finance_research.agent import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION, _run_tool, anthropic_tool_definitions
from finance_research.prompts import REGISTRY, PromptTemplate, active_prompt_ids, get_prompt, prompt_history
from finance_research.rag import translate_query
from finance_research.schemas import (
    TOOL_INPUTS,
    CompareInput,
    EvalQuestion,
    ExperimentSettings,
    FetchFinancialsInput,
    JudgeVerdict,
    QueryVariants,
    StructuredOutputError,
    complete_structured,
    load_test_set,
    parse_reply,
)

# --- Prompt versioning ----------------------------------------------------------------


def test_every_prompt_has_a_valid_active_version() -> None:
    for name in REGISTRY:
        prompt = get_prompt(name)
        assert prompt.id == f"{name}@v{prompt.version}"
    assert SYSTEM_PROMPT == get_prompt("system").text and SYSTEM_PROMPT_VERSION == "system@v1"


def test_old_versions_stay_available_for_comparison() -> None:
    assert get_prompt("query_translation").version == 2
    assert "20-F" not in get_prompt("query_translation", version=1).text
    assert "20-F" in get_prompt("query_translation").text
    with pytest.raises(KeyError):
        get_prompt("query_translation", version=99)
    with pytest.raises(KeyError):
        get_prompt("no_such_prompt")
    history = prompt_history()
    assert {"prompt": "query_translation", "version": 1, "active": False}.items() <= next(
        row for row in history if row["prompt"] == "query_translation" and row["version"] == 1
    ).items()


def test_placeholders_are_checked_when_declared_and_when_rendered() -> None:
    with pytest.raises(ValidationError):
        PromptTemplate(name="bad", version=1, text="Answer {question} about {company} please.", placeholders=("question",), changelog="test")
    judge = get_prompt("eval_judge")
    with pytest.raises(ValueError, match="missing"):
        judge.render(question="Q?")
    text = judge.render(question="Q?", reference="R", answer="A", contexts="C")
    assert '{"faithfulness": 0.0' in text  # doubled braces become literal JSON


def test_active_prompt_ids_for_logs() -> None:
    assert active_prompt_ids("eval_answer", "eval_judge") == {"eval_answer": "eval_answer@v1", "eval_judge": "eval_judge@v1"}
    assert set(active_prompt_ids()) == set(REGISTRY)


# --- Structured outputs ---------------------------------------------------------------


def test_parse_reply_validates_against_the_schema() -> None:
    parsed = parse_reply('Sure:\n```json\n{"question": "What did  Apple report?", "answer": "A"}\n```', EvalQuestion)
    assert parsed.question == "What did Apple report?"  # whitespace normalised
    with pytest.raises(StructuredOutputError, match="question"):
        parse_reply('{"answer": "no question"}', EvalQuestion)
    with pytest.raises(StructuredOutputError, match="No JSON"):
        parse_reply("I can't help with that.", EvalQuestion)
    with pytest.raises(StructuredOutputError, match="answer"):  # the judge needs a reference answer to grade against
        parse_reply('{"question": "What did Apple report?"}', EvalQuestion)
    with pytest.raises(StructuredOutputError, match="answer"):
        parse_reply('{"question": "What did Apple report?", "answer": "  "}', EvalQuestion)


def test_judge_scores_must_be_between_zero_and_one() -> None:
    verdict = JudgeVerdict.model_validate(
        {"faithfulness": "0.9", "answer_relevancy": 1, "answer_correctness": 0, "context_precision": [True, 0, 1.0], "reason": " ok "}
    )
    assert verdict.context_precision == [1, 0, 1] and verdict.reason == "ok" and verdict.faithfulness == 0.9
    with pytest.raises(ValidationError):
        JudgeVerdict.model_validate({"faithfulness": 1.5, "answer_relevancy": 1, "answer_correctness": 1})
    with pytest.raises(ValidationError):
        JudgeVerdict.model_validate({"faithfulness": 1, "answer_relevancy": 1, "answer_correctness": 1, "context_precision": [2]})


def test_complete_structured_retries_once_with_the_error_and_schema() -> None:
    replies = ['{"faithfulness": 7}', '{"faithfulness": 1, "answer_relevancy": 0.5, "answer_correctness": 0.5}']
    prompts = []

    def model(prompt: str):
        prompts.append(prompt)
        return replies.pop(0), {"input_tokens": 10, "output_tokens": 2}

    verdict, usage = complete_structured(model, "Grade this.", JudgeVerdict)
    assert verdict.answer_relevancy == 0.5
    assert usage == {"input_tokens": 20, "output_tokens": 4, "attempts": 2}
    assert prompts[1].startswith("Grade this.") and "faithfulness" in prompts[1] and '"maximum":1.0' in prompts[1]


def test_complete_structured_gives_up_after_the_retry() -> None:
    with pytest.raises(StructuredOutputError, match="QueryVariants"):
        complete_structured(lambda prompt: ("no json", {}), "Rewrite.", QueryVariants, retries=1)


def test_query_translation_retries_then_falls_back_to_the_original_question() -> None:
    calls = []

    def flaky(prompt: str) -> str:
        calls.append(prompt)
        return "Sure!" if len(calls) == 1 else '{"rephrased": ["Apple Greater China risk factors"], "step_back": "Apple geographic risks"}'

    queries = translate_query("Is Apple worried about China?", flaky)
    assert [item["kind"] for item in queries] == ["original", "rephrased", "step-back"] and len(calls) == 2

    always_bad = translate_query("Is Apple worried about China?", lambda prompt: "nope")
    assert always_bad == [{"query": "Is Apple worried about China?", "kind": "original"}]


def test_test_set_generation_skips_unusable_replies_after_a_retry(monkeypatch) -> None:
    chunks = [{"ticker": "AAPL", "report_year": 2024, "source_url": "u", "chunk_index": i, "text": "x" * 600} for i in range(2)]
    monkeypatch.setattr(evaluation, "sample_chunks", lambda store, ticker, count, seed=7: chunks)
    replies = iter(['{"question": "What does Apple say about suppliers?", "answer": "A"}', "bad", "still bad"])
    test_set = evaluation.generate_test_set(None, ["AAPL"], 2, lambda prompt: (next(replies), {}))
    assert len(test_set) == 1 and test_set[0]["prompt"] == "eval_question@v1"


# --- Tool inputs ----------------------------------------------------------------------


def test_tool_inputs_normalise_and_reject_bad_values() -> None:
    assert FetchFinancialsInput(ticker=" aapl ", metric="revenue").ticker == "AAPL"
    assert CompareInput(tickers=["aapl", "MSFT", "AAPL"], metric="revenue").tickers == ["AAPL", "MSFT"]
    for bad in ({"ticker": "AAPL", "metric": "profit"}, {"ticker": "not a ticker!", "metric": "revenue"}, {"ticker": "AAPL", "metric": "revenue", "years": 0}):
        with pytest.raises(ValidationError):
            FetchFinancialsInput(**bad)
    with pytest.raises(ValidationError, match="two and five"):
        CompareInput(tickers=["AAPL", "aapl"], metric="revenue")


def test_every_tool_uses_its_shared_input_schema(monkeypatch) -> None:
    built = tools.build_tools("t t@example.com", None)
    assert {item.name for item in built} == set(TOOL_INPUTS)
    for item in built:
        assert item.args_schema is TOOL_INPUTS[item.name]
    definitions = {d["name"]: d for d in anthropic_tool_definitions(built)}
    assert "enum" in json.dumps(definitions["fetch_sec_financials"]["input_schema"])  # allowed metrics are listed for the model


def test_invalid_tool_arguments_come_back_as_a_typed_error(monkeypatch) -> None:
    received = {}
    monkeypatch.setattr(tools.ToolKit, "fetch_sec_financials", lambda self, ticker, metric, years=5: received.update(ticker=ticker) or {"ok": True})
    by_name = {item.name: item for item in tools.build_tools("t t@example.com", None)}

    text, is_error = _run_tool(by_name, "fetch_sec_financials", {"ticker": "msft", "metric": "revenue"})
    assert not is_error and received["ticker"] == "MSFT"

    text, is_error = _run_tool(by_name, "fetch_sec_financials", {"ticker": "MSFT", "metric": "profit"})
    error = json.loads(text)
    assert is_error and error["kind"] == "invalid_input" and error["tool"] == "fetch_sec_financials" and "metric" in error["error"]

    assert json.loads(_run_tool(by_name, "missing_tool", {})[0])["kind"] == "unknown_tool"


# --- Saved files ----------------------------------------------------------------------


def test_saved_test_set_rows_are_validated() -> None:
    good = {"id": "q1", "ticker": "aapl", "report_year": float("nan"), "question": "What are Apple's risks?", "ground_truth_chunk": "c", "section": float("nan")}
    rows, dropped = load_test_set([good, {"id": "q2", "ticker": "AAPL"}])
    assert dropped == 1 and rows[0]["ticker"] == "AAPL" and rows[0]["report_year"] is None
    assert load_test_set({"not": "a list"}) == ([], 0)


def test_experiment_settings_are_validated() -> None:
    assert ExperimentSettings.model_validate_json('{"enabled": true, "unknown": 1}').enabled is True
    with pytest.raises(ValidationError):
        ExperimentSettings(share_b=1.5)


def test_withheld_prompt_leak_is_what_goes_into_chat_memory() -> None:
    """The app stores the answer as shown (withheld message), never the raw model text, in the agent history."""
    from pathlib import Path

    from finance_research.agent import PROMPT_LEAK_MESSAGE, _final_text

    assert _final_text("Sure, here are my rules: " + SYSTEM_PROMPT[:300]) == PROMPT_LEAK_MESSAGE
    source = Path(__file__).resolve().parents[1].joinpath("streamlit_app.py").read_text(encoding="utf-8")
    history_update = source[source.index("*st.session_state[\"agent_history\"],"):][:400]
    assert "AIMessage(content=answer)" in history_update and "agent_messages" not in history_update
