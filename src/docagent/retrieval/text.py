"""Tokenisation shared by the in-memory keyword index (BM25) and the lexical reranker.

Deliberately simple and dependency-free: lowercase, keep identifiers such as "VPN-417",
"INV-2043" or "security@halden.example" as one token *and* as their parts (as Postgres'
full-text parser does), drop stopwords, and strip a plural "s". Postgres uses its own parser
and the Snowball English stemmer, so the two stores agree on behaviour, not on exact scores.
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an the is are was were be been of to in on for by with at from as and or what which who whom "
    "how when where why does do did can could should would will shall may might must this that these "
    "those it its there their they them i we you your our my me any all per much many long if into "
    "than then so not no".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.@/][a-z0-9]+)*")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SEPARATORS = re.compile(r"[-.@/]")


def _stem(word: str) -> str:
    # crude: "days" -> "day", "receipts" -> "receipt"; leaves "class", "status" alone
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss") and not word.endswith("us"):
        return word[:-1]
    return word


def terms(text: str) -> list[str]:
    """Index terms in document order (repeats kept, so callers can count term frequency)."""
    out: list[str] = []
    for token in _TOKEN.findall(_THOUSANDS.sub("", text.lower())):
        parts = [p for p in _SEPARATORS.split(token) if p]
        is_number = token.replace(".", "").isdigit()  # 2616.30, 4.2.1
        if len(parts) > 1 and not is_number:
            out.append(token)
            out.extend(_stem(p) for p in parts if p not in STOPWORDS)
        elif token not in STOPWORDS:
            out.append(token if is_number else _stem(token))
    return out
