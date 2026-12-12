"""Plain-text cleanup shared by extraction, summary, and speech."""

from __future__ import annotations

import re
from collections import Counter

_MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_PAGE_NUMBER = re.compile(r"(?:page\s+)?\d{1,4}|[-–—]\s*\d{1,4}\s*[-–—]?", re.IGNORECASE)
_MARKDOWN_BULLET = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_BLANK_RUNS = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t]{2,}")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_EMPTY_FIGURE = {
    "none",
    "n/a",
    "na",
    "empty",
    "no additional visual information",
    "no additional visual information.",
    "nothing else",
}


def compact_len(text: str) -> int:
    return len("".join(text.split()))


def normalize_extracted_text(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = _SPACES.sub(" ", text)
    text = _BLANK_RUNS.sub("\n\n", text)
    return text.strip()


def strip_markdown_debris(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MARKDOWN_HEADING.sub("", text)
    text = text.replace("**", "").replace("__", "")
    text = _MARKDOWN_BULLET.sub("", text)
    text = _BLANK_RUNS.sub("\n\n", text)
    return text.strip()


def strip_repeated_margin_lines(page_texts: list[str]) -> list[str]:
    """Drop running headers and footers that show up on most pages."""
    if len(page_texts) < 3:
        return list(page_texts)

    parsed: list[tuple[str | None, str | None, list[str]]] = []
    firsts: list[str] = []
    lasts: list[str] = []
    for text in page_texts:
        lines = text.splitlines()
        occupied = [index for index, line in enumerate(lines) if line.strip()]
        if not occupied:
            parsed.append((None, None, lines))
            continue
        first = lines[occupied[0]].strip()
        last = lines[occupied[-1]].strip()
        parsed.append((first, last, lines))
        firsts.append(first)
        if last != first:
            lasts.append(last)

    threshold = max(2, (len(page_texts) * 3 + 4) // 5)
    drop_first = {
        line
        for line, count in Counter(firsts).items()
        if count >= threshold and len(line) <= 90
    }
    drop_last = {
        line
        for line, count in Counter(lasts).items()
        if count >= threshold and len(line) <= 90
    }
    numbered_lasts = [line for line in lasts if _PAGE_NUMBER.fullmatch(line)]
    drop_page_numbers = len(numbered_lasts) >= threshold

    cleaned: list[str] = []
    for first, last, lines in parsed:
        if not lines:
            cleaned.append("")
            continue
        occupied = [index for index, line in enumerate(lines) if line.strip()]
        skip: set[int] = set()
        if occupied and lines[occupied[0]].strip() in drop_first:
            skip.add(occupied[0])
        if len(occupied) > 1:
            last_line = lines[occupied[-1]].strip()
            if last_line in drop_last or (drop_page_numbers and _PAGE_NUMBER.fullmatch(last_line)):
                skip.add(occupied[-1])
        kept = [line for index, line in enumerate(lines) if index not in skip]
        cleaned.append(normalize_extracted_text("\n".join(kept)))
    return cleaned


def combine_pages(numbered: list[tuple[int, str]], label_pages: bool) -> str:
    parts: list[str] = []
    for number, text in numbered:
        body = text.strip()
        if not body:
            continue
        parts.append(f"Page {number}\n{body}" if label_pages else body)
    return "\n\n".join(parts)


def merge_body_and_figure(body: str, figure: str) -> str:
    figure = strip_markdown_debris(figure)
    body = body.strip()
    if not figure or figure.lower() in _EMPTY_FIGURE:
        return body
    figure_compact = "".join(figure.split()).lower()
    body_compact = "".join(body.split()).lower()
    if len(figure_compact) < 20 or (body_compact and figure_compact in body_compact):
        return body
    return f"{body}\n\n{figure}" if body else figure


def split_for_summary(text: str, limit: int = 7000) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        pieces = [paragraph] if len(paragraph) <= limit else _hard_wrap(paragraph, limit)
        for piece in pieces:
            extra = len(piece) + (2 if current else 0)
            if current and size + extra > limit:
                chunks.append("\n\n".join(current))
                current = [piece]
                size = len(piece)
            else:
                current.append(piece)
                size += extra
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def split_for_speech(text: str, limit: int = 420) -> list[str]:
    sentences: list[str] = []
    for paragraph in text.split("\n"):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        parts = _SENTENCE_BREAK.split(paragraph)
        sentences.extend(part.strip() for part in parts if part.strip())
    if not sentences and text.strip():
        sentences = [re.sub(r"\s+", " ", text).strip()]

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        pieces = [sentence] if len(sentence) <= limit else _hard_wrap(sentence, limit)
        for piece in pieces:
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= limit:
                current = f"{current} {piece}"
            else:
                chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks


def truncate_for_speech(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text.rfind(".", 0, limit)
    if cut < limit // 2:
        cut = limit
        return text[:cut].strip(), True
    return text[: cut + 1].strip(), True


def _hard_wrap(text: str, limit: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > limit:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(word), limit):
                chunks.append(word[start : start + limit])
            continue
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= limit:
            current = f"{current} {word}"
        else:
            chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks
