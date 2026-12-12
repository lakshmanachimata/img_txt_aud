"""Decide whether each PDF page is digital text, a scan, or a mix of both.

Native text is read from the file. A full-page scan with a usable hidden OCR
layer is read from that layer. A scan without usable text, or lettering stored
as vector paths, is rendered and sent to the vision model. A digital page that
also contains a large figure keeps its text and asks the vision model only for
the figure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PIL import Image

from app.errors import UserInputError
from app.textutil import compact_len, normalize_extracted_text

SCAN_COVERAGE = 0.80
FIGURE_COVERAGE = 0.18
MIN_USABLE_CHARS = 80
MIN_ALNUM_RATIO = 0.45
VECTOR_DRAWING_MIN = 400


@dataclass
class PageSignals:
    native_text: str = ""
    ocr_text: str = ""
    plain_text: str = ""
    largest_image_coverage: float = 0.0
    content_figure_coverage: float = 0.0
    drawing_count: int = 0
    glyphless_font: bool = False


@dataclass
class PageWork:
    number: int
    kind: str
    extraction: str
    reason: str
    native_chars: int
    ocr_chars: int
    image_coverage: float
    text: str
    image_path: Path | None


def usable_text(text: str) -> bool:
    compact = "".join(text.split())
    if len(compact) < MIN_USABLE_CHARS:
        return False
    alnum = sum(character.isalnum() for character in compact)
    return alnum / len(compact) >= MIN_ALNUM_RATIO


def decide_page(signals: PageSignals) -> tuple[str, str, str]:
    """Return kind, extraction method, and a short reason."""
    native_ok = usable_text(signals.native_text)
    plain_ok = usable_text(signals.plain_text)
    ocr_ok = usable_text(signals.ocr_text)
    plain_chars = compact_len(signals.plain_text)
    scan_like = signals.largest_image_coverage >= SCAN_COVERAGE or signals.glyphless_font

    if native_ok and signals.content_figure_coverage >= FIGURE_COVERAGE:
        return (
            "mixed",
            "native_text+vision",
            "Selectable text plus a large figure. The text is read from the file and the figure is described by the vision model.",
        )
    if native_ok:
        return (
            "text",
            "native_text",
            "Selectable text is dense enough to read directly.",
        )
    if scan_like and (ocr_ok or plain_ok):
        return (
            "image",
            "embedded_ocr",
            "Scanned page with a usable OCR text layer. That layer is read directly.",
        )
    if scan_like:
        return (
            "image",
            "vision",
            "Scanned page without a usable text layer. The page image is read by the vision model.",
        )
    if signals.drawing_count > VECTOR_DRAWING_MIN and not plain_ok:
        return (
            "image",
            "vision",
            "Lettering is stored as vector paths, so the page is rendered and read as an image.",
        )
    if plain_chars < 8 and signals.largest_image_coverage < 0.05 and signals.drawing_count < 20:
        return (
            "empty",
            "skipped",
            "No text or images on this page.",
        )
    if plain_chars >= 8 and signals.largest_image_coverage < SCAN_COVERAGE:
        return (
            "text",
            "native_text",
            "Short text page. The text layer is used.",
        )
    return (
        "image",
        "vision",
        "Too little selectable text. The page is read as an image.",
    )


def document_kind(pages: list[PageWork]) -> str:
    kinds = {page.kind for page in pages if page.kind != "empty"}
    if not kinds:
        return "empty"
    if kinds == {"text"}:
        return "text"
    if kinds == {"image"}:
        return "image"
    return "mixed"


def prepare_pdf(path: Path, dest: Path, dpi: int, max_pages: int) -> list[PageWork]:
    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise UserInputError(f"Could not open this PDF. {exc}") from exc
    try:
        if document.needs_pass:
            raise UserInputError("This PDF is password protected.")
        if document.page_count == 0:
            raise UserInputError("This PDF has no pages.")
        if document.page_count > max_pages:
            raise UserInputError(
                f"This PDF has {document.page_count} pages. The limit is {max_pages}."
            )
        dest.mkdir(parents=True, exist_ok=True)
        pages: list[PageWork] = []
        for index, page in enumerate(document):
            signals = extract_signals(page)
            kind, extraction, reason = decide_page(signals)
            text = ""
            image_path = None
            if extraction in {"native_text", "embedded_ocr", "native_text+vision"}:
                text = normalize_extracted_text(signals.plain_text)
            if extraction in {"vision", "native_text+vision"}:
                image_path = dest / f"page-{index + 1}.png"
                _render_page(page, image_path, dpi)
            pages.append(
                PageWork(
                    number=index + 1,
                    kind=kind,
                    extraction=extraction,
                    reason=reason,
                    native_chars=compact_len(signals.native_text),
                    ocr_chars=compact_len(signals.ocr_text),
                    image_coverage=signals.largest_image_coverage,
                    text=text,
                    image_path=image_path,
                )
            )
        return pages
    finally:
        document.close()


def prepare_image(path: Path, dest: Path) -> list[PageWork]:
    dest.mkdir(parents=True, exist_ok=True)
    image_path = dest / "page-1.png"
    try:
        with Image.open(path) as image:
            _flatten_image(image).save(image_path, "PNG")
    except Exception as exc:
        raise UserInputError(f"Could not open this image. {exc}") from exc
    return [
        PageWork(
            number=1,
            kind="image",
            extraction="vision",
            reason="Uploaded image.",
            native_chars=0,
            ocr_chars=0,
            image_coverage=1.0,
            text="",
            image_path=image_path,
        )
    ]


def extract_signals(page: pymupdf.Page) -> PageSignals:
    native_parts: list[str] = []
    ocr_parts: list[str] = []
    try:
        raw = page.get_text("rawdict")
    except Exception:
        raw = {"blocks": []}
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = _span_text(span)
                if _span_is_hidden(span):
                    ocr_parts.append(text)
                else:
                    native_parts.append(text)
    try:
        plain = page.get_text("text", sort=True) or ""
    except Exception:
        plain = ""

    native = "".join(native_parts)
    ocr = "".join(ocr_parts)
    if compact_len(native) < 8 and compact_len(ocr) < 8 and compact_len(plain) >= 8:
        native = plain

    largest, content = _image_metrics(page)
    drawings = 0
    if compact_len(plain) < MIN_USABLE_CHARS:
        try:
            drawings = len(page.get_drawings())
        except Exception:
            drawings = 0
    glyphless = False
    try:
        glyphless = any("Glyphless" in str(font[3] or "") for font in page.get_fonts())
    except Exception:
        glyphless = False
    return PageSignals(
        native_text=native,
        ocr_text=ocr,
        plain_text=plain,
        largest_image_coverage=largest,
        content_figure_coverage=content,
        drawing_count=drawings,
        glyphless_font=glyphless,
    )


def _span_is_hidden(span: dict) -> bool:
    """Invisible OCR layers use render mode 3, or alpha 0 in current PyMuPDF."""
    if int(span.get("render_mode") or 0) == 3:
        return True
    alpha = span.get("alpha")
    if alpha is None:
        return False
    try:
        return float(alpha) <= 0
    except (TypeError, ValueError):
        return False


def _span_text(span: dict) -> str:
    text = span.get("text")
    if isinstance(text, str) and text:
        return text
    chars = span.get("chars") or []
    return "".join(char.get("c", "") for char in chars if isinstance(char, dict))


def _image_metrics(page: pymupdf.Page) -> tuple[float, float]:
    area = abs(page.rect)
    if area <= 0:
        return 0.0, 0.0
    largest = 0.0
    content = 0.0
    try:
        infos = page.get_image_info()
    except Exception:
        return 0.0, 0.0
    for info in infos:
        bbox = info.get("bbox")
        if not bbox:
            continue
        rect = pymupdf.Rect(bbox) & page.rect
        if rect.is_empty:
            continue
        coverage = abs(rect) / area
        largest = max(largest, coverage)
        height_ratio = rect.height / page.rect.height if page.rect.height else 0
        if coverage >= 0.15 and height_ratio >= 0.12:
            content = max(content, coverage)
    return min(largest, 1.0), min(content, 1.0)


def _flatten_image(image: Image.Image) -> Image.Image:
    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _render_page(page: pymupdf.Page, path: Path, dpi: int) -> None:
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    pixmap.save(str(path))
