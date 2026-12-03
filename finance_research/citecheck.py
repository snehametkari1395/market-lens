"""Check that every source an answer cites is one the app actually retrieved.

The Sources list under an answer is built from the tool results, so it can't contain an invented
source. The answer text can: the model may write a link to a filing it never fetched, or a
reference number like [7] when only three sources exist. This module finds those references and
marks each one:

- "matched":  the link is a URL from the tool results, or the number is within the Sources list
- "general":  a link to a site's home page (e.g. https://www.sec.gov), not a specific source
- "unknown":  the link wasn't retrieved, or the number points past the end of the Sources list

It confirms that a cited source exists. It does not check that the source supports the sentence
it's attached to; that would need a judge model per claim.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

_MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
_BARE_URL = re.compile(r"https?://[^\s<>\"'\])]+")
_NUMBERED = re.compile(r"\[(\d{1,3}(?:\s*[,–-]\s*\d{1,3})*)\](?!\()")

STATUS_LABELS = {
    "matched": "✓ A source the app retrieved",
    "general": "• General website link, not a specific source",
    "unknown": "⚠ Not among the retrieved sources",
}


def normalize_url(url: str) -> str:
    """Compare URLs loosely: case-insensitive scheme and host, no fragment, no trailing slash or punctuation."""
    url = url.strip().rstrip(".,;:!?")
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    query = f"?{parts.query}" if parts.query else ""
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}{path}{query}"


def _urls_in(value: Any) -> set[str]:
    """Every URL anywhere in a tool result (source_url, filing_url, sources lists, nested records)."""
    found: set[str] = set()
    if isinstance(value, str):
        found.update(match.group(0) for match in _BARE_URL.finditer(value))
    elif isinstance(value, dict):
        for item in value.values():
            found |= _urls_in(item)
    elif isinstance(value, list):
        for item in value:
            found |= _urls_in(item)
    return found


def _numbers(spec: str) -> list[int]:
    """'2' -> [2]; '1, 3' -> [1, 3]; '2-4' -> [2, 3, 4] (capped so a typo can't explode)."""
    numbers: list[int] = []
    for part in re.split(r"\s*,\s*", spec):
        bounds = [int(item) for item in re.split(r"\s*[–-]\s*", part) if item]
        if len(bounds) == 2 and bounds[0] <= bounds[1] <= bounds[0] + 20:
            numbers.extend(range(bounds[0], bounds[1] + 1))
        else:
            numbers.extend(bounds)
    return numbers


def check_citations(answer: str, citations: list[dict[str, str]], tool_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Find the links and [n] references in an answer and check each against what was retrieved."""
    known = {normalize_url(item["url"]) for item in citations if item.get("url")}
    for result in tool_results:
        known |= {normalize_url(url) for url in _urls_in(result.get("content"))}

    references: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(text: str, kind: str, status: str) -> None:
        if (kind, text) in seen:
            return
        seen.add((kind, text))
        references.append({"text": text, "kind": kind, "status": status})

    text = answer or ""
    linked = []
    for match in _MARKDOWN_LINK.finditer(text):
        linked.append(match.group(2))
    without_links = _MARKDOWN_LINK.sub(" ", text)
    linked.extend(match.group(0) for match in _BARE_URL.finditer(without_links))

    for url in linked:
        normalized = normalize_url(url)
        if normalized in known:
            status = "matched"
        elif urlsplit(normalized).path in ("", "/") and not urlsplit(normalized).query:
            status = "general"
        else:
            status = "unknown"
        add(url.rstrip(".,;:!?"), "link", status)

    for match in _NUMBERED.finditer(without_links):
        for number in _numbers(match.group(1)):
            add(f"[{number}]", "number", "matched" if 1 <= number <= len(citations) else "unknown")

    counts = {status: sum(1 for item in references if item["status"] == status) for status in STATUS_LABELS}
    return {
        "checked": len(references),
        "matched": counts["matched"],
        "general": counts["general"],
        "unknown": counts["unknown"],
        "references": references,
    }
