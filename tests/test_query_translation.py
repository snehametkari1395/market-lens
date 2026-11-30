from finance_research import rag, tools
from finance_research.rag import parse_query_variants, search_filings_translated, translate_query
from finance_research.tools import ToolKit

QUESTION = "Is Apple worried about China?"


def test_parse_reads_rephrasings_and_step_back_from_json() -> None:
    reply = """```json
    {"rephrased": ["Apple risk factors Greater China geopolitical", "is apple worried about china?",
                   "Apple net sales Greater China segment"],
     "step_back": "What are Apple's main geographic and supply-chain risks?"}
    ```"""
    queries = parse_query_variants(reply, QUESTION)
    assert [item["kind"] for item in queries] == ["original", "rephrased", "rephrased", "step-back"]
    assert queries[0]["query"] == QUESTION
    assert "is apple worried about china?" not in [item["query"] for item in queries[1:]]  # duplicate of the original


def test_parse_falls_back_to_original_question() -> None:
    assert parse_query_variants("Sorry, I can't help.", QUESTION) == [{"query": QUESTION, "kind": "original"}]
    assert parse_query_variants('{"rephrased": "not a list"', QUESTION) == [{"query": QUESTION, "kind": "original"}]


def test_translate_query_sends_the_question_in_the_prompt() -> None:
    prompts = []

    def generate(prompt: str) -> str:
        prompts.append(prompt)
        return '{"rephrased": ["a", "b"], "step_back": "c"}'

    assert [item["query"] for item in translate_query(QUESTION, generate)] == [QUESTION, "a", "b", "c"]
    assert QUESTION in prompts[0] and "10-K" in prompts[0]


def chunk(name: str) -> dict:
    return {"text": name, "ticker": "AAPL", "report_year": 2025, "accession": "x", "chunk_index": name, "source_url": "u"}


def test_translated_search_fuses_results_found_by_several_versions(monkeypatch) -> None:
    lists = {QUESTION: ["A", "B"], "risk factors China": ["C", "B"], "broad risks": ["B", "D"]}
    monkeypatch.setattr(rag, "search_filings", lambda store, ticker, query, year, count, strategy: [chunk(n) for n in lists[query]])
    queries = [{"query": q, "kind": k} for q, k in zip(lists, ["original", "rephrased", "step-back"])]
    results = search_filings_translated(None, "AAPL", queries, count=3)
    assert results[0]["text"] == "B" and results[0]["matched_queries"] == 3  # found by every version
    assert [item["rank"] for item in results] == [1, 2, 3]
    assert 0 < results[-1]["relevance"] < results[0]["relevance"] <= 1


def test_toolkit_uses_translation_and_survives_a_failed_rewrite(monkeypatch) -> None:
    monkeypatch.setattr(tools, "search_filings", lambda store, ticker, question, report_year, strategy: [chunk("solo")])
    monkeypatch.setattr(tools, "search_filings_translated", lambda store, ticker, queries, report_year, strategy: [
        {**chunk("fused"), "rank": 1}])

    translated = ToolKit("t t@example.com", object(), query_translator=lambda prompt: '{"rephrased": ["x"], "step_back": "y"}')
    result = translated.search_filing_knowledge("AAPL", QUESTION)
    assert "fused" in result["results"][0]["text"]
    assert [item["kind"] for item in result["retrieval"]["queries"]] == ["original", "rephrased", "step-back"]

    def broken(prompt: str) -> str:
        raise RuntimeError("model down")

    fallback = ToolKit("t t@example.com", object(), query_translator=broken).search_filing_knowledge("AAPL", QUESTION)
    assert "solo" in fallback["results"][0]["text"]
    assert "model down" in fallback["retrieval"]["query_translation_error"]

    plain = ToolKit("t t@example.com", object()).search_filing_knowledge("AAPL", QUESTION)
    assert plain["retrieval"]["query_translation"] is False and len(plain["retrieval"]["queries"]) == 1
