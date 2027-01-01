"""Tests for src/answerability.py and src/gate_analysis.py. Fake scorers and models only."""

from click.testing import CliRunner

from src.answerability import GateDecision, LLMGate, QAGate, judge_prompt, parse_verdict
from src.gate_analysis import decisions_for, main, run_gates, summarize
from src.retrieval import Chunk, Evidence, RetrievalConfig, Retriever
from tests.test_retrieval import fake_embed

EVIDENCE = [Evidence(Chunk("shipping", "Shipping", 0, "Express shipping takes one to two business days."), 0.7)]


# ------------------------------------------------------------------ QA gate


def test_qa_gate_is_answerable_when_the_span_beats_the_null_score():
    gate = QAGate(scorer=lambda question, context: ("one to two business days", 8.0, 2.0))
    decision = gate.judge("How long is express shipping?", EVIDENCE)
    assert decision.answerable and "one to two" in decision.detail


def test_qa_gate_refuses_when_the_null_score_wins():
    gate = QAGate(scorer=lambda question, context: ("shipping", 1.0, 5.0))
    assert not gate("What does express shipping cost?", EVIDENCE)


def test_qa_margin_makes_the_gate_stricter():
    scorer = lambda question, context: ("span", 4.0, 3.0)  # margin +1.0
    assert QAGate(scorer=scorer, min_margin=0.5)("q", EVIDENCE)
    assert not QAGate(scorer=scorer, min_margin=2.0)("q", EVIDENCE)


def test_qa_gate_passes_the_evidence_text_to_the_scorer():
    seen = []
    QAGate(scorer=lambda question, context: seen.append(context) or ("", 0.0, 1.0)).judge("q", EVIDENCE)
    assert "Express shipping takes one to two business days." in seen[0]


# ----------------------------------------------------------------- LLM gate


def test_parse_verdict_reads_both_labels_and_treats_anything_else_as_no():
    assert parse_verdict("ANSWERABLE") == (True, "ANSWERABLE")
    assert parse_verdict("  not_answerable.") == (False, "NOT_ANSWERABLE")
    assert parse_verdict("NOT ANSWERABLE")[0] is False
    assert parse_verdict("I think maybe")[0] is False


def test_judge_prompt_holds_the_passages_and_the_question():
    prompt = judge_prompt("How long is express shipping?", EVIDENCE)
    assert "[shipping] Express shipping takes" in prompt
    assert prompt.endswith("Verdict:")


def test_llm_gate_uses_the_model_reply():
    assert LLMGate(lambda prompt: "ANSWERABLE")("q", EVIDENCE)
    assert not LLMGate(lambda prompt: "NOT_ANSWERABLE")("q", EVIDENCE)


# ------------------------------------------------------------- side by side


class FixedGate:
    def __init__(self, name, answerable):
        self.name, self.answerable = name, answerable

    def judge(self, question, evidence):
        return GateDecision(self.answerable, "fixed")


def make_retriever():
    chunks = [
        Chunk("refunds", "Refunds", 0, "Standard purchases are refundable within 30 calendar days with the order ID."),
        Chunk("shipping", "Shipping", 0, "A delivery address can be changed only before the warehouse packs the order."),
    ]
    return Retriever(chunks, fake_embed, RetrievalConfig(top_k=2, min_score=0.3))


CASES = [
    {"id": "s1", "question": "Are standard purchases refundable with the order ID?", "should_abstain": False},
    {"id": "u1", "question": "Cafeteria vegetarian lunch menu", "should_abstain": True},
    {"id": "n1", "question": "Is the order ID refundable within the warehouse delivery address?", "should_abstain": True},
]


def test_gates_run_only_when_the_dense_threshold_passes():
    gates = {"yes gate": FixedGate("yes gate", True)}
    rows = run_gates(make_retriever(), CASES, gates)
    by_id = {row["id"]: row for row in rows}
    assert by_id["s1"]["layer1"] and "yes gate" in by_id["s1"]["gates"]
    assert not by_id["u1"]["layer1"] and by_id["u1"]["gates"] == {}


def test_summary_lists_the_cases_each_rule_gets_wrong():
    gates = {"strict": FixedGate("strict", False), "loose": FixedGate("loose", True)}
    rows = run_gates(make_retriever(), CASES, gates)
    summary = summarize(rows, ["strict", "loose"])
    # The strict gate refuses everything that reaches it, so the supported case is missed.
    assert "s1" in summary["dense + strict"]["refused_but_should_answer"]
    # The loose gate lets the near-miss through, so only the dense threshold protects us.
    assert summary["dense + loose"]["correct"] == summary["dense only"]["correct"]
    assert decisions_for(rows[1], "dense + strict") is False


def test_cli_refuses_the_final_test():
    result = CliRunner().invoke(main, ["--cases", "data/evaluation/cases.json"])
    assert result.exit_code != 0 and "final test" in result.output
