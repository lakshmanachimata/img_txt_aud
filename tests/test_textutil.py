from app.textutil import (
    combine_pages,
    merge_body_and_figure,
    normalize_extracted_text,
    split_for_speech,
    split_for_summary,
    strip_markdown_debris,
    strip_repeated_margin_lines,
    truncate_for_speech,
)


def test_hyphenated_line_breaks_are_joined():
    assert normalize_extracted_text("exam-\nple   value") == "example value"


def test_running_headers_and_footers_are_removed():
    pages = [
        "Acme Quarterly\nRevenue rose in the north.\nPage 1",
        "Acme Quarterly\nCosts fell in the south.\nPage 2",
        "Acme Quarterly\nHiring stayed flat.\nPage 3",
    ]
    cleaned = strip_repeated_margin_lines(pages)
    assert cleaned[0] == "Revenue rose in the north."
    assert "Acme Quarterly" not in "\n".join(cleaned)
    assert "Page 1" not in cleaned[0]


def test_page_labels_are_added_for_multipage_text():
    combined = combine_pages([(1, "Alpha"), (2, ""), (3, "Beta")], label_pages=True)
    assert combined == "Page 1\nAlpha\n\nPage 3\nBeta"


def test_figure_text_that_repeats_the_body_is_dropped():
    body = "Revenue rose in every region during the quarter."
    assert merge_body_and_figure(body, body) == body
    assert merge_body_and_figure(body, "none") == body
    merged = merge_body_and_figure(body, "The bar chart peaks in March at 12 million.")
    assert "March" in merged
    assert merged.startswith(body)


def test_markdown_markers_are_removed_from_model_output():
    cleaned = strip_markdown_debris("## Summary\n\n**Revenue** rose.\n- North led.")
    assert "#" not in cleaned
    assert "**" not in cleaned
    assert cleaned.startswith("Summary")
    assert "North led." in cleaned


def test_summary_chunks_respect_the_limit():
    text = "\n\n".join(f"Paragraph {index} " + ("word " * 40) for index in range(20))
    chunks = split_for_summary(text, limit=500)
    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)


def test_speech_is_split_into_short_pieces():
    text = " ".join(f"Sentence {index} is ready for narration." for index in range(40))
    chunks = split_for_speech(text, limit=120)
    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)


def test_long_speech_is_cut_on_a_sentence():
    text = ("This sentence ends here. " * 50).strip()
    shortened, truncated = truncate_for_speech(text, 180)
    assert truncated
    assert shortened.endswith(".")
    assert len(shortened) <= 180
