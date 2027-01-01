"""Tests for src/reranking.py, using a fake scorer so no model is downloaded."""

import re

from src.retrieval import Chunk, RetrievalConfig, Retriever
from src.reranking import rerank, rerank_cases
from src.retrieval_analysis import candidate_thresholds
from tests.test_retrieval import fake_embed

CHUNKS = [
    Chunk("refunds", "Refunds", 0, "Standard purchases are refundable within 30 calendar days."),
    Chunk("shipping", "Shipping", 0, "A delivery address can be changed only before the warehouse packs the order."),
]


def overlap_scorer(question, passages):
    """Fake cross-encoder: the number of words the question and passage share."""
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    return [float(len(words & set(re.findall(r"[a-z0-9]+", p.lower())))) for p in passages]


def make_retriever():
    return Retriever(CHUNKS, fake_embed, RetrievalConfig(top_k=2, min_score=0.0))


def test_rerank_orders_by_the_new_scores_and_keeps_metadata():
    result = make_retriever().retrieve("Can the delivery address be changed before the warehouse packs the order?")
    reranked = rerank(result, overlap_scorer, min_score=3.0)
    assert reranked.top_k[0].chunk.doc_id == "shipping"
    assert reranked.top_k[0].chunk.position == 0
    assert reranked.top_k[0].score >= reranked.top_k[1].score
    assert reranked.supported


def test_rerank_applies_its_own_threshold():
    result = make_retriever().retrieve("Cafeteria vegetarian lunch menu")
    assert not rerank(result, overlap_scorer, min_score=2.0).supported


def test_rerank_cases_returns_rows_for_the_analysis():
    cases = [
        {"id": "s1", "question": "Are standard purchases refundable?", "expected_sources": ["refunds"], "should_abstain": False},
        {"id": "u1", "question": "Cafeteria vegetarian lunch menu", "expected_sources": [], "should_abstain": True},
    ]
    rows = rerank_cases(make_retriever(), overlap_scorer, cases)
    assert rows[0]["first_rank"] == 1 and rows[0]["supported"]
    assert rows[1]["first_rank"] is None and not rows[1]["supported"]


def test_candidate_thresholds_sit_between_scores():
    rows = [{"best_score": 1.0}, {"best_score": 3.0}, {"best_score": 3.0}]
    assert candidate_thresholds(rows) == [0.99, 2.0, 3.01]
