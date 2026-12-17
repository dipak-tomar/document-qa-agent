import pytest

from docagent.ingest.chunking import chunk_text, split_sentences
from docagent.ingest.pdf import extract_pages, tesseract_available


def test_text_pdf_extracts_every_page_with_its_own_text(sample_bytes):
    pages, warnings = extract_pages(sample_bytes("halden_employee_handbook.pdf"))
    assert [p.page_no for p in pages] == [1, 2, 3, 4, 5, 6]
    assert "22 days of annual leave" in pages[1].text
    assert not any(p.ocr for p in pages)
    assert warnings == []


def test_scanned_pdf_without_ocr_is_reported_not_silently_empty(sample_bytes):
    pages, warnings = extract_pages(sample_bytes("invoice_INV-2042_scanned.pdf"), ocr_enabled=False)
    assert pages[0].text == ""
    assert "no text layer" in warnings[0]


@pytest.mark.ocr
@pytest.mark.skipif(not tesseract_available(), reason="tesseract binary not installed")
def test_scanned_pdf_is_ocrd(sample_bytes):
    pages, warnings = extract_pages(sample_bytes("invoice_INV-2042_scanned.pdf"))
    assert pages[0].ocr is True
    assert "Corvid Cloud Services" in pages[0].text
    assert "931.00" in pages[0].text


def test_ocr_page_cap(sample_bytes):
    pages, warnings = extract_pages(sample_bytes("invoice_INV-2042_scanned.pdf"), ocr_max_pages=0)
    assert pages[0].text == ""
    assert warnings  # either "limit reached" or "tesseract not installed", never silent


def test_not_a_pdf_raises_value_error():
    with pytest.raises(ValueError):
        extract_pages(b"this is not a pdf")


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} has some words in it." for i in range(60))
    chunks = chunk_text(text, chunk_size=200, overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # the start of each chunk repeats the end of the previous one
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.split(". ")[0] in prev


def test_long_unbroken_text_is_hard_wrapped():
    chunks = chunk_text("x" * 1000, chunk_size=300, overlap=50)
    assert all(len(c) <= 300 for c in chunks)
    assert len(chunks) >= 4


def test_split_sentences_flattens_line_breaks():
    assert split_sentences("One line\nwrapped. Two!  Three?") == ["One line wrapped.", "Two!", "Three?"]


def test_ingest_is_idempotent(service, sample_bytes):
    before = len(service.list_documents())
    again = service.ingest(sample_bytes("halden_employee_handbook.pdf"), "renamed.pdf")
    assert again.already_ingested
    assert len(service.list_documents()) == before


def test_chunk_ids_map_to_pages(service):
    hits = service.store.dense_search(service.embedder.embed_query("401(k) match"), top_k=1)
    chunk = hits[0].chunk
    assert chunk.filename == "halden_employee_handbook.pdf" and chunk.page_no == 6
    assert chunk.id.startswith(f"{chunk.doc_id}:p6:")
