"""Tests for src/retrieval.py.

These tests need no model download. A tiny fake embedder turns words into vectors, so
chunking, metadata, top-k and the threshold are checked quickly and offline.
"""

import re
import zlib

import numpy as np
import pytest

from src.retrieval import (
    Chunk,
    RetrievalConfig,
    Retriever,
    chunk_document,
    load_chunks,
)

DIMENSIONS = 256


def fake_embed(texts):
    """Bag-of-words vectors of unit length. Texts with shared words score higher."""
    vectors = np.zeros((len(texts), DIMENSIONS))
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vectors[row, zlib.crc32(word.encode()) % DIMENSIONS] += 1
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


SAMPLE = """# Sample Policy

First paragraph about refunds
for standard purchases.

Second paragraph about shipping addresses.
"""


# ------------------------------------------------------------------ chunking


def test_chunk_document_splits_paragraphs_and_keeps_metadata():
    chunks = chunk_document("sample", SAMPLE)
    assert [c.position for c in chunks] == [0, 1]
    assert all(c.doc_id == "sample" and c.title == "Sample Policy" for c in chunks)
    assert chunks[0].text == "First paragraph about refunds for standard purchases."
    assert chunks[0].chunk_id == "sample#0"


def test_chunk_document_without_title_uses_the_doc_id():
    chunks = chunk_document("plain", "Just one paragraph.")
    assert chunks[0].title == "plain"


def test_real_knowledge_base_chunks_keep_source_metadata():
    chunks = load_chunks()
    doc_ids = {c.doc_id for c in chunks}
    assert doc_ids == {"account-security", "incidents", "refunds", "response-style", "shipping", "subscriptions"}
    for chunk in chunks:
        assert chunk.title and chunk.text
    for doc_id in doc_ids:
        positions = [c.position for c in chunks if c.doc_id == doc_id]
        assert positions == list(range(len(positions)))


def test_every_chunk_text_comes_verbatim_from_its_file():
    for chunk in load_chunks():
        source = open(f"data/knowledge_base/{chunk.doc_id}.md", encoding="utf-8").read()
        assert chunk.text in re.sub(r"\s+", " ", source)


def test_exclude_ids_leaves_a_document_out():
    chunks = load_chunks(exclude_ids=("response-style",))
    assert "response-style" not in {c.doc_id for c in chunks}


# ---------------------------------------------------------------- retrieval


@pytest.fixture
def retriever():
    chunks = [
        Chunk("refunds", "Refunds", 0, "Standard purchases are refundable within 30 calendar days with the order ID."),
        Chunk("shipping", "Shipping", 0, "A delivery address can be changed only before the warehouse packs the order."),
        Chunk("incidents", "Incidents", 0, "Publish outage status updates at least every 30 minutes."),
    ]
    return Retriever(chunks, fake_embed, RetrievalConfig(top_k=2, min_score=0.20))


def test_retrieve_returns_top_k_with_source_metadata(retriever):
    result = retriever.retrieve("Can the delivery address be changed before the warehouse packs the order?")
    assert len(result.top_k) == 2  # top_k limits the results
    best = result.top_k[0]
    assert best.chunk.doc_id == "shipping"
    assert best.chunk.title == "Shipping" and best.chunk.position == 0
    assert best.score >= result.top_k[1].score  # sorted best first


def test_supported_question_passes_the_threshold(retriever):
    result = retriever.retrieve("Are standard purchases refundable with the order ID?")
    assert result.supported
    assert result.evidence[0].chunk.doc_id == "refunds"


def test_unsupported_question_abstains(retriever):
    result = retriever.retrieve("Cafeteria vegetarian lunch menu")
    assert result.top_k  # the nearest chunks are still reported for analysis
    assert not result.supported
    assert result.evidence == []


def test_threshold_decides_support():
    chunks = [Chunk("refunds", "Refunds", 0, "Standard purchases are refundable within 30 days.")]
    question = "Are standard purchases refundable?"
    loose = Retriever(chunks, fake_embed, RetrievalConfig(top_k=1, min_score=0.01))
    strict = Retriever(chunks, fake_embed, RetrievalConfig(top_k=1, min_score=0.99))
    assert loose.retrieve(question).supported
    assert not strict.retrieve(question).supported
