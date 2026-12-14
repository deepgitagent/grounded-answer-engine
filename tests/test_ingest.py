"""Deterministic ingestion/chunking tests — no API, no models, no data. Fast for CI."""

from gae.ingest import _blocks_from_markdown, chunk_blocks, _split_sentences


def test_markdown_detects_heading_and_paras():
    blocks = _blocks_from_markdown("# Title\n\nFirst para.\n\nSecond para.")
    kinds = [b["kind"] for b in blocks]
    assert "heading" in kinds
    assert sum(1 for b in blocks if b["kind"] == "para") == 2


def test_chunking_produces_sectioned_chunks():
    blocks = _blocks_from_markdown("# Section A\n\n" + ("word " * 400))
    chunks = chunk_blocks(blocks, target=500, overlap=50)
    assert chunks                                  # non-empty
    assert all("text" in c and "section" in c for c in chunks)
    assert chunks[0]["section"] == "Section A"     # heading attached


def test_sentence_splitter():
    assert len(_split_sentences("One. Two. Three.")) == 3
