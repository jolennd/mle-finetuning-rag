"""Tests for src/retrieval_analysis.py. They use the fake embedder, so no model download."""

from click.testing import CliRunner

from src.retrieval import Chunk, RetrievalConfig, Retriever
from src.retrieval_analysis import (
    main,
    retrieval_metrics,
    score_cases,
    separation_summary,
    split_tuning,
    threshold_sweep,
)
from tests.test_retrieval import fake_embed

CHUNKS = [
    Chunk("refunds", "Refunds", 0, "Standard purchases are refundable within 30 calendar days with the order ID."),
    Chunk("shipping", "Shipping", 0, "A delivery address can be changed only before the warehouse packs the order."),
    Chunk("response-style", "Style", 0, "Cite every policy claim and escalate when the evidence is insufficient."),
]


def case(case_id, question, sources, abstain):
    return {"id": case_id, "question": question, "expected_sources": sources, "should_abstain": abstain}


CASES = [
    case("s1", "Are standard purchases refundable with the order ID?", ["refunds"], False),
    case("s2", "Can the delivery address be changed before the warehouse packs the order?", ["shipping"], False),
    case("u1", "Cafeteria vegetarian lunch menu", [], True),
    case("u2", "Bicycle parking near the office", [], True),
]


def make_rows(top_k=2):
    retriever = Retriever(CHUNKS, fake_embed, RetrievalConfig(top_k=top_k, min_score=0.2))
    return score_cases(retriever, CASES)


def test_split_keeps_the_mix_in_both_halves():
    cases = [case(f"s{i}", "q", ["refunds"], False) for i in range(4)] + [case(f"u{i}", "q", [], True) for i in range(2)]
    calibration, probe = split_tuning(cases)
    assert len(calibration) + len(probe) == len(cases)
    assert {c["id"] for c in calibration}.isdisjoint({c["id"] for c in probe})
    assert sum(c["should_abstain"] for c in calibration) == 1
    assert sum(c["should_abstain"] for c in probe) == 1


def test_retrieval_metrics_find_the_expected_sources():
    metrics = retrieval_metrics(make_rows())
    assert metrics["supported_cases"] == 2
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0


def test_metrics_count_style_chunks_that_outrank_the_expected_policy():
    rows = [
        {"id": "s1", "supported": True, "expected": ["refunds"], "first_rank": 2, "best_score": 0.5,
         "top": [("response-style", 0, 0.5), ("refunds", 0, 0.4)]},
    ]
    metrics = retrieval_metrics(rows)
    assert metrics["supported_where_style_chunk_ranks_above_expected_or_expected_missed"] == 1
    assert metrics["mrr"] == 0.5


def test_threshold_sweep_counts_kept_and_wrongly_kept():
    rows = make_rows()
    low, high = threshold_sweep(rows, [0.0, 0.99])
    assert low["supported_kept"] == 2 and low["unsupported_wrongly_kept"] == 2
    assert high["supported_kept"] == 0 and high["unsupported_wrongly_kept"] == 0


def test_separation_summary_reports_overlap():
    rows = [
        {"id": "s1", "supported": True, "best_score": 0.40},
        {"id": "u1", "supported": False, "best_score": 0.55},
    ]
    summary = separation_summary(rows)
    assert not summary["separable"]
    assert summary["unsupported_above_lowest_supported"] == ["u1"]


def test_separation_summary_reports_a_clean_gap():
    rows = [
        {"id": "s1", "supported": True, "best_score": 0.60},
        {"id": "u1", "supported": False, "best_score": 0.30},
    ]
    assert separation_summary(rows)["separable"]


def test_cli_refuses_the_final_test():
    result = CliRunner().invoke(main, ["--cases", "data/evaluation/cases.json"])
    assert result.exit_code != 0
    assert "final test" in result.output


def test_separation_summary_has_nothing_to_compare_when_a_group_is_empty():
    from src.retrieval_analysis import separation_summary

    assert separation_summary([{"supported": True, "best_score": 0.5, "id": "a"}]) is None
