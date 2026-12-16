"""Split page text into overlapping chunks for retrieval.

Design choices:
  * Chunks never cross a page boundary. That costs a little context at page breaks, but it
    means every chunk maps to exactly one page, so a citation can always name the page.
  * We pack whole sentences up to `chunk_size` characters, and start the next chunk with the
    last sentence(s) of the previous one (up to `overlap` characters) so a fact that sits on
    a chunk boundary is still retrievable with its context.
"""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    return [s for s in _SENTENCE_END.split(flat) if s]


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    sentences: list[str] = []
    for sentence in split_sentences(text):
        # A single very long "sentence" (e.g. a table flattened to one line) is hard-wrapped.
        while len(sentence) > chunk_size:
            sentences.append(sentence[:chunk_size])
            sentence = sentence[chunk_size - overlap :]
        sentences.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence])) > chunk_size:
            chunks.append(" ".join(current))
            # carry trailing sentences into the next chunk as overlap
            carried: list[str] = []
            for prev in reversed(current):
                if len(" ".join([prev, *carried])) > overlap:
                    break
                carried.insert(0, prev)
            current = carried
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks
