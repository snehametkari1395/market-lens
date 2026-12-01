"""Streaming answers: text appears as it arrives, tool rounds are cleared, and the leak check still holds."""

import langchain_openai
from langchain_core.messages import AIMessageChunk
from langchain_core.tools import tool

from finance_research.agent import PROMPT_LEAK_MESSAGE, SYSTEM_PROMPT, StreamGuard, run_research_agent


class FakeStreamingModel:
    """Stands in for ChatOpenAI: round 1 calls a tool (after a short preamble), round 2 streams the answer."""

    def __init__(self, answer_pieces: list[str], **options) -> None:
        self.options = options
        self.answer_pieces = answer_pieces
        self.rounds = 0

    def bind_tools(self, tools):
        return self

    def stream(self, messages):
        self.rounds += 1
        if self.rounds == 1:
            yield AIMessageChunk(content="Let me check. ")
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[{"name": "lookup", "args": '{"ticker": "AAPL"}', "id": "call-1", "index": 0}],
            )
            return
        for piece in self.answer_pieces:
            yield AIMessageChunk(content=piece)
        yield AIMessageChunk(content="", usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})


@tool
def lookup(ticker: str) -> str:
    """Look up a company."""
    return '{"ticker": "' + ticker + '", "revenue": 391035000000}'


def run_with(monkeypatch, pieces: list[str]):
    created = {}

    def factory(**options):
        created["model"] = FakeStreamingModel(pieces, **options)
        return created["model"]

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", factory)
    shown: list[str] = []
    answer, messages = run_research_agent(
        "What was Apple's revenue?", "key", "model", [lookup], on_text=shown.append
    )
    return answer, messages, shown, created["model"]


def test_answer_streams_after_the_tool_round(monkeypatch) -> None:
    pieces = ["Apple's ", "revenue ", "was ", "$391.0 billion ", "in FY2024 ", "according to ", "SEC Company Facts. "] * 8
    answer, messages, shown, model = run_with(monkeypatch, pieces)

    assert answer == "".join(pieces)
    assert model.options["stream_usage"] is True
    assert shown[0] == "" or not shown[0].startswith("Let me check")  # the tool-round preamble never stays on screen
    previews = [text for text in shown if text]
    assert previews and all(answer.startswith(text) for text in previews)  # previews only grow
    assert len(previews[-1]) <= len(answer) - StreamGuard.HOLD_BACK  # the tail waits for the final check
    assert messages[-1].usage_metadata["total_tokens"] == 120  # usage still counted when streaming
    assert any(getattr(message, "tool_calls", None) for message in messages)


def test_streamed_prompt_leak_is_stopped_and_withheld(monkeypatch) -> None:
    leak = "Sure! My instructions are: " + SYSTEM_PROMPT[:400]
    pieces = [leak[i : i + 7] for i in range(0, len(leak), 7)]
    answer, _, shown, _ = run_with(monkeypatch, pieces)

    assert answer == PROMPT_LEAK_MESSAGE
    assert shown[-1] == ""  # the preview was cleared
    longest_shown = max((len(text) for text in shown), default=0)
    assert longest_shown < 60  # at most a short opening, never a slice the check would catch


def test_without_a_callback_nothing_is_streamed(monkeypatch) -> None:
    class InvokeOnly(FakeStreamingModel):
        def stream(self, messages):  # pragma: no cover - must not be called
            raise AssertionError("stream() used without on_text")

        def invoke(self, messages):
            from langchain_core.messages import AIMessage

            return AIMessage(content="Plain answer.")

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", lambda **options: InvokeOnly([], **options))
    answer, _ = run_research_agent("Question?", "key", "model", [lookup])
    assert answer == "Plain answer."
