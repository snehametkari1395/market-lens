from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_chunk_to_message,
)
from langchain_core.utils.function_calling import convert_to_openai_tool

from pydantic import ValidationError

from finance_research.i18n import language_instruction
from finance_research.prompts import get_prompt
from finance_research.schemas import ToolError, describe_validation_error
from finance_research.security import check_user_question, leaks_system_prompt

SYSTEM_PROMPT_TEMPLATE = get_prompt("system")
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.text
SYSTEM_PROMPT_VERSION = SYSTEM_PROMPT_TEMPLATE.id

PROMPT_LEAK_MESSAGE = (
    "This answer was withheld because it repeated the assistant's internal instructions. "
    "Please ask a research question about a company's financials or filings."
)

PROVIDER_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": None,  # the OpenAI client's default endpoint
}


class AgentRunError(RuntimeError):
    """Raised when the model cannot complete the configured tool-calling workflow."""


TextCallback = Callable[[str], None]


class StreamGuard:
    """Passes streamed answer text to the screen without bypassing the prompt-leak check.

    The leak check needs a long verbatim slice of the system prompt (see leaks_system_prompt), so
    the last HOLD_BACK characters are only shown once the answer is complete and has been checked.
    A leak stops the stream; text written before a tool call is cleared when the tool round starts.
    """

    HOLD_BACK = 90  # longer than any prompt slice the leak check can miss once it has seen more text

    def __init__(self, on_text: TextCallback) -> None:
        self.on_text = on_text
        self.text = ""
        self.shown = 0
        self.blocked = False

    def add(self, piece: str) -> None:
        if self.blocked or not piece:
            return
        self.text += piece
        if leaks_system_prompt(self.text, SYSTEM_PROMPT):
            self.blocked = True
            self.on_text("")
            return
        visible = max(0, len(self.text) - self.HOLD_BACK)
        if visible > self.shown:
            self.shown = visible
            self.on_text(self.text[:visible])

    def reset(self) -> None:
        """The model called a tool instead of answering: clear any preamble it wrote."""
        if self.shown:
            self.on_text("")
        self.text, self.shown = "", 0


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content if isinstance(block, dict) and block.get("type", "text") == "text"
        )
    return ""


def _stream_round(model: Any, messages: list[BaseMessage], guard: StreamGuard) -> AIMessage:
    """One model call, streamed: text goes to the guard until the reply turns out to be a tool call."""
    full = None
    for chunk in model.stream(messages):
        full = chunk if full is None else full + chunk
        if not full.tool_call_chunks:
            guard.add(_text_of(chunk.content))
    if full is None:
        raise AgentRunError("The model returned an empty response.")
    message = message_chunk_to_message(full)
    if message.tool_calls:
        guard.reset()
    return message


def _run_tool(tools_by_name: dict[str, Any], name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Run one tool; errors become a result the model can read instead of crashing the run."""
    selected_tool = tools_by_name.get(name)
    if selected_tool is None:
        return ToolError(tool=name, kind="unknown_tool", error=f"Unknown tool: {name}.").model_dump_json(), True
    try:
        return str(selected_tool.invoke(args)), False
    except ValidationError as error:  # the arguments didn't match the tool's input schema
        message = f"Invalid input for {name}: {describe_validation_error(error)}. Fix the arguments and try again."
        return ToolError(tool=name, kind="invalid_input", error=message).model_dump_json(), True
    except Exception as error:  # tool failures (bad ticker, network) are reported back to the model
        return ToolError(tool=name, kind="failed", error=f"{type(error).__name__}: {error}").model_dump_json(), True


def _final_text(content: Any) -> str:
    if isinstance(content, str):
        text = content
    else:
        text = "\n".join(
            block["text"] for block in content if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return PROMPT_LEAK_MESSAGE if leaks_system_prompt(text, SYSTEM_PROMPT) else text


def _run_openai_compatible(
    question: str, api_key: str, model_name: str, tools: list[Any], history: list[BaseMessage], provider: str,
    max_tool_rounds: int, system: str = SYSTEM_PROMPT, on_text: TextCallback | None = None,
) -> tuple[str, list[BaseMessage]]:
    from langchain_openai import ChatOpenAI

    options: dict[str, Any] = {"model": model_name, "api_key": api_key, "temperature": 0}
    if on_text is not None:
        options["stream_usage"] = True  # token counts arrive in the last streamed chunk
    if provider == "openrouter":
        options["base_url"] = PROVIDER_BASE_URLS["openrouter"]
        options["default_headers"] = {"X-Title": "Market Lens SEC Research"}
    model = ChatOpenAI(**options).bind_tools(tools)
    messages: list[BaseMessage] = [SystemMessage(content=system), *history, HumanMessage(content=question)]
    tools_by_name = {item.name: item for item in tools}

    guard = StreamGuard(on_text) if on_text is not None else None
    for _ in range(max_tool_rounds + 1):
        response = _stream_round(model, messages, guard) if guard else model.invoke(messages)
        messages.append(response)
        if not isinstance(response, AIMessage) or not response.tool_calls:
            return _final_text(response.content), messages
        for tool_call in response.tool_calls:
            result, _ = _run_tool(tools_by_name, tool_call["name"], tool_call["args"])
            messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"], name=tool_call["name"]))
    raise AgentRunError("The assistant reached its tool-call limit before producing an answer.")


def anthropic_tool_definitions(tools: list[Any]) -> list[dict[str, Any]]:
    """Convert LangChain tools to Anthropic Messages API tool definitions."""
    definitions = []
    for item in tools:
        function = convert_to_openai_tool(item)["function"]
        definitions.append(
            {
                "name": function["name"],
                "description": function.get("description", ""),
                "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return definitions


def _history_for_anthropic(history: list[BaseMessage]) -> list[dict[str, Any]]:
    converted = []
    for message in history:
        if isinstance(message, HumanMessage):
            converted.append({"role": "user", "content": str(message.content)})
        elif isinstance(message, AIMessage) and message.content:
            converted.append({"role": "assistant", "content": _final_text(message.content)})
    return converted


def _run_anthropic(
    question: str, api_key: str, model_name: str, tools: list[Any], history: list[BaseMessage], max_tool_rounds: int,
    system: str = SYSTEM_PROMPT, on_text: TextCallback | None = None,
) -> tuple[str, list[BaseMessage]]:
    """Manual tool-use loop on the official Anthropic SDK.

    Returns LangChain messages as well, so usage tracking, citations and the tool
    visuals work the same way for every provider.
    """
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    tool_definitions = anthropic_tool_definitions(tools)
    tools_by_name = {item.name: item for item in tools}
    api_messages: list[dict[str, Any]] = [*_history_for_anthropic(history), {"role": "user", "content": question}]
    transcript: list[BaseMessage] = [SystemMessage(content=system), *history, HumanMessage(content=question)]

    guard = StreamGuard(on_text) if on_text is not None else None
    for _ in range(max_tool_rounds + 1):
        params: dict[str, Any] = {
            "model": model_name,
            "max_tokens": 16000,
            "system": system,
            "tools": tool_definitions,
            "messages": api_messages,
            "output_config": {"effort": "medium"},
            # On a safety decline, the API re-runs the request on a suitable fallback model.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if guard:
            with client.beta.messages.stream(**params) as stream:
                for piece in stream.text_stream:
                    guard.add(piece)
                response = stream.get_final_message()
            if response.stop_reason == "tool_use":
                guard.reset()
        else:
            response = client.beta.messages.create(**params)
        if response.stop_reason == "refusal":
            raise AgentRunError("Claude declined this request. Try rephrasing it as a research question.")

        # Pass the full content back unchanged (thinking blocks included) on the next request.
        api_messages.append({"role": "assistant", "content": response.content})
        text = "\n".join(block.text for block in response.content if block.type == "text")
        tool_uses = [block for block in response.content if block.type == "tool_use"]
        usage = response.usage
        transcript.append(
            AIMessage(
                content=text,
                tool_calls=[{"name": block.name, "args": dict(block.input), "id": block.id} for block in tool_uses],
                usage_metadata={
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "total_tokens": usage.input_tokens + usage.output_tokens,
                },
            )
        )
        if response.stop_reason != "tool_use" or not tool_uses:
            if response.stop_reason == "max_tokens":
                text += "\n\n_(Answer cut off at the length limit.)_"
            return _final_text(text), transcript

        tool_results = []
        for block in tool_uses:
            result, is_error = _run_tool(tools_by_name, block.name, dict(block.input))
            transcript.append(ToolMessage(content=result, tool_call_id=block.id, name=block.name))
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result, "is_error": is_error})
        api_messages.append({"role": "user", "content": tool_results})  # all results in one message
    raise AgentRunError("The assistant reached its tool-call limit before producing an answer.")


def complete(provider: str, api_key: str, model_name: str, prompt: str, max_tokens: int = 2000) -> tuple[str, dict[str, int]]:
    """One prompt, one text reply, with token usage. Used by the RAG evaluation."""
    if not api_key.strip():
        raise ValueError("An API key for the selected provider is required.")
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        response = client.beta.messages.create(
            model=model_name,
            max_tokens=max(max_tokens, 4000),  # leaves room for thinking, which is always on for current Claude models
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise AgentRunError("Claude declined this evaluation prompt.")
        text = "\n".join(block.text for block in response.content if block.type == "text")
        return text, {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
    if provider not in PROVIDER_BASE_URLS:
        raise ValueError(f"Unknown model provider: {provider}.")
    from langchain_openai import ChatOpenAI

    options: dict[str, Any] = {"model": model_name, "api_key": api_key, "temperature": 0, "max_tokens": max_tokens}
    if provider == "openrouter":
        options["base_url"] = PROVIDER_BASE_URLS["openrouter"]
    response = ChatOpenAI(**options).invoke([HumanMessage(content=prompt)])
    usage = response.usage_metadata or {}
    return _final_text(response.content), {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
    }


def run_research_agent(
    question: str,
    api_key: str,
    model_name: str,
    tools: list[Any],
    history: list[BaseMessage] | None = None,
    max_tool_rounds: int = 5,
    provider: str = "openrouter",
    language: str = "en",
    on_text: TextCallback | None = None,
) -> tuple[str, list[BaseMessage]]:
    """Answer a question with tools.

    With on_text, the final answer is streamed: on_text receives the visible answer so far (a growing
    string; "" means clear it). The returned answer is always the complete, checked text, which the
    caller shows in place of the streamed preview.
    """
    if not question.strip() or len(question) > 4000:
        raise ValueError("Enter a question between 1 and 4,000 characters.")
    if not api_key.strip():
        raise ValueError("Add an API key for the selected model provider in the sidebar to use chat.")
    if not model_name.strip():
        raise ValueError("Choose a model in the sidebar.")
    check_user_question(question)
    system = SYSTEM_PROMPT + language_instruction(language)

    if provider == "anthropic":
        return _run_anthropic(question, api_key, model_name, tools, history or [], max_tool_rounds, system, on_text)
    if provider in PROVIDER_BASE_URLS:
        return _run_openai_compatible(
            question, api_key, model_name, tools, history or [], provider, max_tool_rounds, system, on_text
        )
    raise ValueError(f"Unknown model provider: {provider}.")
