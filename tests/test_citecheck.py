"""Citation check: links and [n] references in an answer must point to sources the app retrieved."""

from finance_research.citecheck import check_citations, normalize_url
from finance_research.conversation import extract_citations
from finance_research.monitoring import summarize_events

FILING = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"
FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"
EIGHT_K = "https://www.sec.gov/Archives/edgar/data/320193/000032019325000010/0000320193-25-000010-index.htm"

TOOL_RESULTS = [
    {"name": "fetch_sec_financials", "content": {"records": [
        {"ticker": "AAPL", "fiscal_year": 2024, "metric": "revenue", "value_usd": 391035000000, "source_url": FACTS}]}},
    {"name": "search_filing_knowledge", "content": {"results": [
        {"ticker": "AAPL", "report_year": 2024, "section": "Item 1A Risk Factors", "text": "...", "source_url": FILING}]}},
    {"name": "get_company_events", "content": {"ticker": "AAPL", "events": [{"filed": "2025-01-30", "filing_url": EIGHT_K}]}},
]
CITATIONS = extract_citations(TOOL_RESULTS)


def check(answer: str) -> dict:
    return check_citations(answer, CITATIONS, TOOL_RESULTS)


def test_links_to_retrieved_sources_are_matched() -> None:
    result = check(f"Revenue was $391.0 billion ([SEC data]({FACTS})). China is a listed risk ([10-K]({FILING}/)), see {EIGHT_K}.")
    assert result["checked"] == 3 and result["matched"] == 3 and result["unknown"] == 0


def test_invented_links_and_out_of_range_numbers_are_unknown() -> None:
    invented = "https://www.sec.gov/Archives/edgar/data/320193/000032019399999999/made-up.htm"
    result = check(f"Apple flags China [1] and tariffs [7], per [this filing]({invented}).")
    statuses = {item["text"]: item["status"] for item in result["references"]}
    assert statuses == {invented: "unknown", "[1]": "matched", "[7]": "unknown"}
    assert result["unknown"] == 2


def test_home_page_links_are_general_not_flagged() -> None:
    result = check("Filings are public at https://www.sec.gov/ for anyone.")
    assert result["general"] == 1 and result["unknown"] == 0 and result["matched"] == 0


def test_number_lists_ranges_and_years_are_handled() -> None:
    result = check(f"See [1, 2] and [2-3]. In [2024] nothing else. Sources: {len(CITATIONS)} listed.")
    assert sorted(item["text"] for item in result["references"]) == ["[1]", "[2]", "[3]"]  # [2024] is not a reference
    assert result["unknown"] == 0
    assert check("No references at all.")["checked"] == 0


def test_url_normalisation_is_loose_but_not_sloppy() -> None:
    assert normalize_url("HTTPS://WWW.SEC.GOV/a/b/#section.") == normalize_url("https://www.sec.gov/a/b")
    assert normalize_url("https://www.sec.gov/a?x=1") != normalize_url("https://www.sec.gov/a")


def test_monitoring_reports_the_citation_rate() -> None:
    events = [
        {"kind": "chat_answer", "citations_checked": 4, "citations_unknown": 1},
        {"kind": "chat_answer", "citations_checked": 0, "citations_unknown": 0},
    ]
    stats = summarize_events(events)
    assert stats["citations_checked"] == 4 and stats["citation_check_rate"] == 0.75
    assert summarize_events([{"kind": "chat_answer"}])["citation_check_rate"] is None
