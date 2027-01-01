"""Tests for src/data_validation.py.

The small tests use made-up records so each rule is checked on its own.
The last test runs every check on the real data files.
"""

import json

from src import data_validation as dv

KB_IDS = {"refunds", "shipping"}
KB_TEXTS = {
    "refunds": "Standard purchases are refundable within 30 calendar days\nwhen the customer provides the order ID.",
    "shipping": "A delivery address can be changed only before the warehouse packs the order.",
}


def good_training():
    return {
        "id": "train-1",
        "context": "[refunds] Standard purchases are refundable.",
        "question": "Can I get a refund?",
        "answer": "Yes. [refunds]",
        "reference_ids": ["refunds"],
    }


def good_case():
    return {
        "id": "case-1",
        "question": "When can a delivery address still be changed?",
        "expected_sources": ["shipping"],
        "required_terms": ["packs"],
        "forbidden_terms": [],
        "should_abstain": False,
        "source_quote": "A delivery address can be changed only before the warehouse packs the order.",
    }


def unsupported_case():
    return {
        "id": "case-2",
        "question": "Can I bring a pet on the bus?",
        "expected_sources": [],
        "required_terms": [],
        "forbidden_terms": [],
        "should_abstain": True,
        "source_quote": "",
    }


# ---------------------------------------------------------------- training


def test_good_training_example_passes():
    assert dv.validate_training([good_training()], KB_IDS) == []


def test_training_missing_field_is_reported():
    example = good_training()
    example["answer"] = ""
    assert any("missing answer" in p for p in dv.validate_training([example], KB_IDS))


def test_training_unknown_reference_is_reported():
    example = good_training()
    example["reference_ids"] = ["refunds", "cafeteria"]
    assert any("unknown source cafeteria" in p for p in dv.validate_training([example], KB_IDS))


def test_training_answer_must_cite_a_listed_source():
    example = good_training()
    example["answer"] = "Yes. [shipping]"
    assert any("not in reference_ids" in p for p in dv.validate_training([example], KB_IDS))


def test_training_duplicate_ids_are_reported():
    problems = dv.validate_training([good_training(), good_training()], KB_IDS)
    assert any("duplicate id train-1" in p for p in problems)


# ------------------------------------------------------------------- cases


def test_good_cases_pass():
    assert dv.validate_cases([good_case(), unsupported_case()], KB_IDS, "tuning") == []


def test_unknown_expected_source_is_reported():
    case = good_case()
    case["expected_sources"] = ["cafeteria"]
    assert any("not in the knowledge base" in p for p in dv.validate_cases([case], KB_IDS, "tuning"))


def test_unsupported_case_must_have_no_sources_or_terms():
    case = unsupported_case()
    case["required_terms"] = ["bus"]
    assert any("should_abstain is true" in p for p in dv.validate_cases([case], KB_IDS, "tuning"))


def test_supported_case_needs_sources_and_terms():
    case = good_case()
    case["required_terms"] = []
    assert any("needs expected_sources and required_terms" in p for p in dv.validate_cases([case], KB_IDS, "tuning"))


# ------------------------------------------------------------------ tuning


def test_good_tuning_case_passes():
    assert dv.validate_tuning([good_case(), unsupported_case()], KB_TEXTS) == []


def test_tuning_term_count_is_limited():
    case = good_case()
    case["required_terms"] = ["a1", "b2", "c3", "d4"]
    assert any("1 to 3 required_terms" in p for p in dv.validate_tuning([case], KB_TEXTS))


def test_tuning_term_may_not_repeat_the_question():
    case = good_case()
    case["required_terms"] = ["address|packs"]  # "address" is in the question
    assert any("already appears in the question" in p for p in dv.validate_tuning([case], KB_TEXTS))


def test_tuning_quote_must_be_verbatim():
    case = good_case()
    case["source_quote"] = "An address can be changed any time."
    assert any("not verbatim" in p for p in dv.validate_tuning([case], KB_TEXTS))


def test_tuning_quote_may_span_a_line_break():
    case = good_case()
    case["source_quote"] = "Standard purchases are refundable within 30 calendar days when the customer provides the order ID."
    assert dv.validate_tuning([case], KB_TEXTS) == []


# -------------------------------------------------------------- separation


def test_separation_passes_for_distinct_layers():
    training = [good_training()]
    evaluation = [{"id": "eval-1", "question": "Is the cafeteria open?"}]
    tuning = [{"id": "tune-1", "question": "Can I bring a pet on the bus?"}]
    assert dv.validate_separation(training, evaluation, tuning) == []


def test_separation_reports_shared_ids_and_reused_questions():
    training = [good_training()]
    evaluation = [{"id": "train-1", "question": "can i get a refund"}]
    tuning = [{"id": "tune-1", "question": "Can I get a refund?"}]
    problems = dv.validate_separation(training, evaluation, tuning)
    assert any("appears in both training and evaluation" in p for p in problems)
    assert any("evaluation question equals a training question" in p for p in problems)
    assert any("tuning question equals a training question" in p for p in problems)


# --------------------------------------------------------------- real data


def test_real_data_layers_are_valid():
    results = dv.validate_all()
    problems = [f"{check}: {p}" for check, found in results.items() for p in found]
    assert problems == []


# ------------------------------------------------- review follow-ups


def test_training_answer_without_citation_is_reported_unless_it_abstains():
    uncited = {**good_training(), "answer": "Yes."}
    assert any("no citation" in problem for problem in dv.validate_training([uncited], KB_IDS))
    abstention = {**good_training(), "answer": "The approved material is insufficient. Escalate for manual review."}
    assert dv.validate_training([abstention], KB_IDS) == []


def test_training_misspelt_citation_is_reported_not_ignored():
    wrong_case = {**good_training(), "answer": "Yes. [Refunds]"}
    assert any("unknown source Refunds" in problem for problem in dv.validate_training([wrong_case], KB_IDS))


def test_separation_withholds_which_tuning_case_matches_the_final_test():
    evaluation = [{**good_case(), "id": "final-1"}]
    tuning = [{**good_case(), "id": "tune-secret"}]
    problems = dv.validate_separation([good_training()], evaluation, tuning)
    assert len(problems) == 1
    assert "tune-secret" not in problems[0] and "1 tuning question" in problems[0]


def test_final_test_is_recognised_by_resolved_path_and_by_content(tmp_path, monkeypatch):
    final = tmp_path / "hidden" / "cases.json"
    final.parent.mkdir()
    final.write_text(json.dumps([good_case()]))
    monkeypatch.setattr(dv, "EVALUATION_PATH", final)
    link = tmp_path / "tuning.json"
    link.symlink_to(final)
    copy = tmp_path / "copy.json"
    copy.write_text(final.read_text())
    other = tmp_path / "other.json"
    other.write_text(json.dumps([{**good_case(), "id": "x", "question": "Something else entirely?"}]))
    assert dv.is_final_test(final) and dv.is_final_test(link) and dv.is_final_test(copy)
    assert not dv.is_final_test(other)


def test_separation_with_a_row_missing_its_id_does_not_crash():
    assert isinstance(dv.validate_separation([{"question": "a?"}], [], []), list)


def test_should_abstain_must_be_a_real_boolean():
    case = good_case()
    case["should_abstain"] = "false"
    assert any("should_abstain must be" in p for p in dv.validate_cases([case], KB_IDS, "evaluation"))

