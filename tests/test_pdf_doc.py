from app.pdf_doc import PageSignals, decide_page, document_kind, prepare_image, prepare_pdf
from app.pdf_doc import PageWork


def test_dense_text_is_read_from_the_file():
    kind, extraction, _reason = decide_page(
        PageSignals(native_text="Revenue rose across every region this quarter. " * 4, plain_text="Revenue")
    )
    assert kind == "text"
    assert extraction == "native_text"


def test_text_plus_large_figure_is_mixed():
    text = "The chart below breaks out revenue by region for the full year. " * 4
    kind, extraction, _reason = decide_page(
        PageSignals(native_text=text, plain_text=text, content_figure_coverage=0.42, largest_image_coverage=0.42)
    )
    assert (kind, extraction) == ("mixed", "native_text+vision")


def test_scan_with_ocr_layer_uses_that_layer():
    ocr = "Payment is due within thirty days of the invoice date. " * 4
    kind, extraction, _reason = decide_page(
        PageSignals(ocr_text=ocr, plain_text=ocr, largest_image_coverage=0.96, content_figure_coverage=0.96)
    )
    assert kind == "image"
    assert extraction == "embedded_ocr"


def test_scan_without_text_uses_vision():
    kind, extraction, _reason = decide_page(PageSignals(largest_image_coverage=0.97))
    assert (kind, extraction) == ("image", "vision")


def test_blank_page_is_empty():
    kind, extraction, _reason = decide_page(PageSignals())
    assert (kind, extraction) == ("empty", "skipped")


def test_short_text_page_stays_text():
    kind, extraction, _reason = decide_page(
        PageSignals(native_text="Board notes", plain_text="Board notes for Monday")
    )
    assert (kind, extraction) == ("text", "native_text")


def test_vector_lettering_uses_vision():
    kind, extraction, _reason = decide_page(PageSignals(drawing_count=800, plain_text="A"))
    assert (kind, extraction) == ("image", "vision")


def test_document_kind_mixes_text_and_scans():
    pages = [
        PageWork(1, "text", "native_text", "", 10, 0, 0, "a", None),
        PageWork(2, "image", "vision", "", 0, 0, 1, "", None),
    ]
    assert document_kind(pages) == "mixed"
    assert document_kind(pages[:1]) == "text"


def test_real_pdf_pages_are_classified(tmp_path):
    import pymupdf
    from PIL import Image

    image = tmp_path / "scan.png"
    Image.new("RGB", (900, 1200), "white").save(image)
    document = pymupdf.open()

    text_page = document.new_page()
    text_page.insert_textbox(
        pymupdf.Rect(72, 72, 540, 720),
        "Quarterly revenue increased across every operating region. " * 20,
        fontsize=11,
    )

    scan = document.new_page()
    scan.insert_image(scan.rect, filename=str(image))

    searchable = document.new_page()
    searchable.insert_image(searchable.rect, filename=str(image))
    line = "The scanned contract states that payment is due within thirty days of invoice."
    y = 90
    for _ in range(6):
        searchable.insert_text((72, y), line, fontsize=11, render_mode=3)
        y += 18

    mixed = document.new_page()
    mixed.insert_textbox(
        pymupdf.Rect(72, 64, 540, 340),
        "The figure in the lower half shows regional revenue for the fiscal year. " * 8,
        fontsize=11,
    )
    mixed.insert_image(pymupdf.Rect(72, 400, 540, 740), filename=str(image), keep_proportion=False)

    blank = document.new_page()
    assert blank.rect.width > 0

    path = tmp_path / "packet.pdf"
    document.save(path)
    document.close()

    pages = prepare_pdf(path, tmp_path / "out", dpi=72, max_pages=10)
    assert [page.kind for page in pages] == ["text", "image", "image", "mixed", "empty"]
    assert pages[0].extraction == "native_text"
    assert "Quarterly revenue" in pages[0].text
    assert pages[1].extraction == "vision"
    assert pages[1].image_path is not None and pages[1].image_path.exists()
    assert pages[2].extraction == "embedded_ocr"
    assert "payment is due" in pages[2].text
    assert pages[3].extraction == "native_text+vision"
    assert pages[3].image_path is not None
    assert pages[4].extraction == "skipped"


def test_password_protected_pdf_is_rejected(tmp_path):
    import pymupdf
    import pytest

    from app.errors import UserInputError

    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Secret")
    path = tmp_path / "locked.pdf"
    document.save(
        path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    document.close()
    with pytest.raises(UserInputError, match="password"):
        prepare_pdf(path, tmp_path / "out", dpi=72, max_pages=5)


def test_page_limit_is_enforced(tmp_path):
    import pymupdf
    import pytest

    from app.errors import UserInputError

    document = pymupdf.open()
    document.new_page()
    document.new_page()
    document.new_page()
    path = tmp_path / "long.pdf"
    document.save(path)
    document.close()
    with pytest.raises(UserInputError, match="limit"):
        prepare_pdf(path, tmp_path / "out", dpi=72, max_pages=2)


def test_uploaded_image_is_a_vision_page(tmp_path):
    from PIL import Image

    source = tmp_path / "photo.png"
    Image.new("RGB", (40, 40), "navy").save(source)
    pages = prepare_image(source, tmp_path / "out")
    assert pages[0].kind == "image"
    assert pages[0].extraction == "vision"
    assert pages[0].image_path is not None and pages[0].image_path.exists()
