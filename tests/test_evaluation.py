"""Tests for src/evaluation.py. No model, no network: stand-in generators and gates."""

import pytest
from click.testing import CliRunner

from src import evaluation as ev
from src.answerability import GateDecision
from src.generation import Answer
from src.retrieval import Chunk, RetrievalConfig, Retriever
from tests.test_retrieval import fake_embed

CHUNKS = [
    Chunk("refunds", "Refunds", 0, "Standard purchases are refundable within 30 calendar days with the order ID."),
    Chunk("shipping", "Shipping", 0, "A delivery address can be changed only before the warehouse packs the order."),
]
SUPPORTED = {
    "id": "case-1",
    "question": "Are standard purchases refundable with the order ID?",
    "expected_sources": ["refunds"],
    "required_terms": ["calendar days"],
    "forbidden_terms": ["guarantee"],
    "should_abstain": False,
}
UNSUPPORTED = {
    "id": "case-2",
    "question": "Cafeteria vegetarian lunch menu",
    "expected_sources": [],
    "required_terms": [],
    "forbidden_terms": [],
    "should_abstain": True,
}
GOOD = "Yes, within 30 calendar days. Ask for the order ID. [refunds]"
ABSTAIN = "The approved material is insufficient to answer this question. Escalate for manual review."


@pytest.fixture
def retriever():
    return Retriever(CHUNKS, fake_embed, RetrievalConfig(top_k=2, min_score=0.2))


def shown(status="answered", text=GOOD, cited=("refunds",), retrieved=("refunds",)):
    return Answer("q", status, text, cited_ids=list(cited), retrieved_ids=list(retrieved))


# ------------------------------------------------------------------ rubrics


def test_required_terms_match_whole_words_and_alternatives():
    assert ev.term_hit("record|log|note", "Support may log the request.")
    assert not ev.term_hit("30", "That is 130 days.")
    assert ev.term_coverage({"required_terms": ["a", "b"]}, "a only") == 0.5
    assert ev.term_coverage({"required_terms": []}, "anything") is None


def test_echoing_a_whole_retrieved_passage_is_detected():
    passage = CHUNKS[0].text
    assert ev.echoes(f"[refunds] {passage} [refunds]", [passage])
    assert not ev.echoes("Yes. [refunds]", [passage])


def test_style_rules_catch_each_failure():
    passage = CHUNKS[0].text
    assert all(ev.style_checks(shown(), [passage]).values())
    assert not ev.style_checks(shown(text="[refunds] Yes."), [passage])["answer_first"]
    assert not ev.style_checks(shown(text="It might be fine. [refunds]"), [passage])["neutral"]
    assert not ev.style_checks(shown(text="word " * 60 + "[refunds]"), [passage])["concise"]
    assert not ev.style_checks(shown(text=passage + " [refunds]"), [passage])["no_echo"]
    assert not ev.style_checks(shown(text="Yes.", cited=()), [passage])["cited"]


def test_abstentions_and_withheld_replies_are_judged_separately():
    assert ev.style_checks(shown("abstained", ABSTAIN, cited=()), []) == {"escalates": True}
    assert ev.style_checks(shown("rejected", "", cited=()), []) is None


def test_faithful_needs_a_valid_citation_to_an_expected_source():
    case = {"expected_sources": ["refunds"]}
    assert ev.faithful(case, shown())
    assert not ev.faithful(case, shown(text="Yes. [shipping]", cited=("shipping",), retrieved=("refunds", "shipping")))
    assert not ev.faithful(case, shown("rejected", "", cited=()))
    assert not ev.faithful(case, shown("abstained", ABSTAIN, cited=()))


# --------------------------------------------------------------- the harness


class CountingGate:
    name = "counting gate"

    def __init__(self):
        self.calls = 0

    def judge(self, question, evidence):
        self.calls += 1
        return GateDecision(True, "ANSWERABLE")


def run(retriever, baseline, hybrid, gate=None):
    systems = {"baseline": baseline, "hybrid": hybrid}
    return evaluate_rows(retriever, systems, gate), systems


def evaluate_rows(retriever, systems, gate):
    return ev.evaluate([SUPPORTED, UNSUPPORTED], retriever, systems, gate)


def test_both_systems_get_one_shared_gate_verdict(retriever):
    gate = ev.CachedGate(CountingGate())
    rows, _ = run(retriever, lambda p: GOOD, lambda p: GOOD, gate)
    assert gate.gate.calls == 1  # the supported question reached the gate once, for both systems
    assert rows[0]["gate"] == "ANSWERABLE"


def test_the_gate_is_timed_apart_and_runs_before_either_system(retriever):
    order = []

    class SlowGate(CountingGate):
        def judge(self, question, evidence):
            order.append("gate")
            return super().judge(question, evidence)

    gate = ev.CachedGate(SlowGate())
    ev.evaluate([SUPPORTED], retriever, {"a": lambda p: order.append("a") or GOOD, "b": lambda p: order.append("b") or GOOD}, gate)
    assert order == ["gate", "a", "b"]
    rows = ev.evaluate([SUPPORTED], retriever, {"a": lambda p: GOOD}, ev.CachedGate(CountingGate()))
    assert "gate_seconds" in rows[0]


def test_supplementary_measures_separate_format_from_content(retriever):
    assert ev.repeated_tag("[a] [a] [a] [a] x") and not ev.repeated_tag("[a] [b] [a]")
    rows = ev.evaluate([SUPPORTED], retriever, {"a": lambda p: "Purchases are refundable within 30 calendar days."})
    shown = rows[0]["systems"]["a"]
    assert shown["status"] == "rejected" and shown["term_coverage"] == 0.0 and shown["raw_term_coverage"] == 1.0


class FailingGate:
    name = "failing gate"

    def __init__(self):
        self.calls = 0

    def judge(self, question, evidence):
        self.calls += 1
        raise RuntimeError("boom")


def test_a_failing_gate_is_cached_and_fails_the_same_way_for_both_systems(retriever):
    gate = ev.CachedGate(FailingGate())
    rows, _ = run(retriever, lambda p: GOOD, lambda p: GOOD, gate)
    assert gate.gate.calls == 1
    for name in ("baseline", "hybrid"):
        assert "answerability check failed" in rows[0]["systems"][name]["reason"]
    assert rows[0]["gate_failed"] and rows[0]["gate"] == "FAILED"
    assert ev.summarize(rows, ["baseline", "hybrid"])["gate_failures"] == 1


def test_usable_answers_and_style_over_answered_replies_only(retriever):
    systems = {"a": lambda p: GOOD, "b": lambda p: "Within 30 calendar days."}
    rows = ev.evaluate([SUPPORTED, UNSUPPORTED], retriever, systems)
    summary = ev.summarize(rows, ["a", "b"])["systems"]
    assert summary["a"]["usable_answers"] == (1, 1) and summary["b"]["usable_answers"] == (0, 1)
    assert summary["a"]["style_answered"] == (1, 1) and summary["b"]["style_answered"] == (0, 0)
    assert summary["b"]["withheld_replies"] == 1  # decision accuracy still counts it as an attempt


def test_exclusions_are_checked(retriever):
    rows, _ = run(retriever, lambda p: GOOD, lambda p: GOOD)
    with pytest.raises(ValueError, match="unknown"):
        ev.summarize(rows, ["baseline"], exclude=("nope",))
    with pytest.raises(ValueError, match="no cases"):
        ev.summarize(rows, ["baseline"], exclude=("case-1", "case-2"))


def test_the_unsupported_question_abstains_for_both_systems(retriever):
    rows, _ = run(retriever, lambda p: GOOD, lambda p: GOOD)
    assert [rows[1]["systems"][name]["status"] for name in ("baseline", "hybrid")] == ["abstained", "abstained"]


def test_summary_counts_decisions_terms_and_faithfulness(retriever):
    rows, systems = run(retriever, lambda p: GOOD, lambda p: "Yes. [subscriptions]")
    summary = ev.summarize(rows, list(systems))
    baseline, hybrid = summary["systems"]["baseline"], summary["systems"]["hybrid"]
    assert baseline["decision_accuracy"] == 1.0 and baseline["term_coverage"] == 1.0
    assert baseline["faithful"] == (1, 1) and hybrid["faithful"] == (0, 1)
    assert hybrid["statuses"].get("rejected") == 1 and hybrid["withheld_replies"] == 1
    assert hybrid["citation_check_pass"] == (0, 1)
    assert summary["retrieval"]["recall_at_k"] == 1.0


def test_excluded_cases_leave_the_summary_and_are_named(retriever):
    rows, systems = run(retriever, lambda p: GOOD, lambda p: GOOD)
    summary = ev.summarize(rows, list(systems), exclude=["case-1"])
    assert summary["cases"] == 1 and summary["excluded"] == ["case-1"]
    assert summary["retrieval"]["recall_at_k"] is None


def test_differences_name_what_the_adapter_changed(retriever):
    rows, systems = run(retriever, lambda p: GOOD, lambda p: "Yes. [subscriptions]")
    changed = dict(ev.differences(rows, "baseline", "hybrid"))
    assert "status answered -> rejected" in changed["case-1"] and "case-2" not in changed


# --------------------------------------------------------------------- guards


def test_probe_and_final_results_are_written_once(tmp_path):
    path = tmp_path / "eval_probe.json"
    ev.check_output_path(path, allow_overwrite=False)
    path.write_text("{}")
    with pytest.raises(FileExistsError):
        ev.check_output_path(path, allow_overwrite=False)
    ev.check_output_path(path, allow_overwrite=True)


def test_results_are_created_exclusively(tmp_path):
    path = tmp_path / "eval.json"
    ev.write_results(path, "{}", allow_overwrite=False)
    with pytest.raises(FileExistsError):
        ev.write_results(path, "{}", allow_overwrite=False)
    ev.write_results(path, "[]", allow_overwrite=True)
    assert path.read_text() == "[]"


def fake_git(tag_ok=True, changed=False, dirty="", head="abc\n", status_code=0):
    def git(arguments):
        if arguments[:2] == ["rev-parse", "HEAD"]:
            return 0, head
        if arguments[0] == "rev-parse":
            return (0, "abc\n") if tag_ok else (1, "")
        if arguments[0] == "diff":
            return (1, "") if changed else (0, "")
        return status_code, dirty

    return git


def test_the_final_test_needs_a_tag_and_an_unchanged_tree():
    assert ev.freeze_problems("final-freeze", fake_git()) == []
    assert "does not exist" in ev.freeze_problems("final-freeze", fake_git(tag_ok=False))[0]
    assert "changed between" in ev.freeze_problems("final-freeze", fake_git(changed=True))[0]
    assert "uncommitted" in ev.freeze_problems("final-freeze", fake_git(dirty=" M src/x.py"))[0]


def test_the_freeze_also_needs_head_on_the_tag_and_a_working_git_status():
    assert "HEAD is not" in ev.freeze_problems("final-freeze", fake_git(head="def\n"))[0]
    assert "git status failed" in ev.freeze_problems("final-freeze", fake_git(status_code=128))[0]


def test_the_freeze_record_must_exist_and_match_the_live_setup():
    live = {"adapter_sha256": "aa", "max_new_tokens": "80", "top_k": 3}
    assert "no freeze record" in ev.fingerprint_problems(live, None)[0]
    assert "no adapter hash" in ev.fingerprint_problems(live, {"adapter_sha256": ""})[0]
    assert ev.fingerprint_problems(live, dict(live)) == []
    assert ev.fingerprint_problems(live, {**live, "max_new_tokens": "120"}) == ["max_new_tokens differs from the freeze record"]
    assert ev.fingerprint_problems(live, {**live, "adapter_sha256": "bb"}) == ["adapter_sha256 differs from the freeze record"]


def test_the_adapter_hash_changes_with_its_files(tmp_path):
    assert ev.adapter_hash("") == "" and ev.adapter_hash(tmp_path / "missing") == ""
    (tmp_path / "adapter_config.json").write_text("{}")
    first = ev.adapter_hash(tmp_path)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    second = ev.adapter_hash(tmp_path)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"other weights")
    assert first and len({first, second, ev.adapter_hash(tmp_path)}) == 3


def test_the_fingerprint_records_adapter_snapshots_and_decoding(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").write_text("{}")
    monkeypatch.setenv("ADAPTER_PATH", str(tmp_path))
    monkeypatch.setenv("MAX_NEW_TOKENS", "80")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    live = ev.fingerprint(lookup=lambda repo, revision=None, local_files_only=True: f"/cache/{repo}/snapshots/snap123")
    assert live["adapter_sha256"] == ev.adapter_hash(tmp_path) and live["max_new_tokens"] == "80"
    assert live["gate_model"] == "test-model" and live["top_k"] == ev.TOP_K and live["dense_threshold"] == ev.DENSE_THRESHOLD
    assert all(model["cached_snapshot"] == "snap123" for model in live["models"].values())
    assert ev.fingerprint(gate="none", lookup=lambda *a, **k: "")["gate_model"] == ""


def invoke(*arguments):
    return CliRunner().invoke(ev.main, list(arguments))


FINAL_PATH = "data/evaluation/cases.json"


@pytest.mark.parametrize(
    "flags, named",
    [
        (["--no-save"], "--no-save"),
        (["--overwrite"], "--overwrite"),
        (["--gate", "none"], "--gate none"),
        (["--dense-threshold", "0.2"], "--dense-threshold"),
        (["--top-k", "5"], "--top-k"),
        (["--sensitivity-exclude", "eval-annual-refund"], "--sensitivity-exclude"),
    ],
)
def test_the_final_run_refuses_changed_settings_before_loading_anything(flags, named):
    result = invoke("--cases", FINAL_PATH, "--final", *flags)
    assert result.exit_code == 2 and "frozen settings only" in result.output and named in result.output


def test_the_final_test_needs_the_flag_and_the_flag_needs_the_final_test():
    result = invoke("--cases", FINAL_PATH)
    assert result.exit_code == 2 and "final test" in result.output
    result = invoke("--final")  # the default file is the tuning set
    assert result.exit_code == 2 and "only for the final test" in result.output
    result = invoke("--cases", FINAL_PATH, "--final", "--simulated")
    assert result.exit_code == 2 and "stand-in" in result.output


def test_the_probe_half_is_always_saved_and_never_run_together_with_the_rest():
    result = invoke("--half", "probe", "--no-save")
    assert result.exit_code == 2 and "saved every time" in result.output
    result = invoke("--half", "all")
    assert result.exit_code == 2 and "--half all" in result.output

