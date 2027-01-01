"""Tests for src/generation.py. No model, no network: the generators are fakes."""

import pytest

from src.generation import (
    ABSTAIN_TEXT,
    GroqGenerator,
    SimulatedGenerator,
    answer,
    build_prompt,
    check_citations,
    extract_citations,
    format_prompt,
    load_style_chunks,
)
from src.retrieval import Chunk, RetrievalConfig, Retriever
from tests.test_retrieval import fake_embed

CHUNKS = [
    Chunk("refunds", "Refunds", 0, "Standard purchases are refundable within 30 calendar days with the order ID."),
    Chunk("shipping", "Shipping", 0, "A delivery address can be changed only before the warehouse packs the order."),
]


@pytest.fixture
def retriever():
    return Retriever(CHUNKS, fake_embed, RetrievalConfig(top_k=2, min_score=0.2))


SUPPORTED = "Are standard purchases refundable with the order ID?"
UNSUPPORTED = "Cafeteria vegetarian lunch menu"


def never_called(prompt):
    raise AssertionError("the generator must not be called")


# ------------------------------------------------------------------- prompt


def test_prompt_lists_evidence_with_source_ids_then_the_question():
    prompt = build_prompt("Q?", [], style_chunks=[Chunk("response-style", "Style", 0, "Cite every claim.")])
    assert prompt == format_prompt("[response-style] Cite every claim.", "Q?")
    assert prompt.endswith("Question: Q?")


def test_real_style_chunks_load_with_their_source_id():
    chunks = load_style_chunks()
    assert chunks and all(chunk.doc_id == "response-style" for chunk in chunks)


# --------------------------------------------------------------- citations


def test_extract_citations_keeps_order_and_drops_repeats():
    assert extract_citations("Yes [refunds]. See also [shipping] and [refunds].") == ["refunds", "shipping"]


def test_check_citations_accepts_only_retrieved_sources():
    assert check_citations("Yes. [refunds]", {"refunds"}) == (True, "")
    ok, reason = check_citations("Yes. [cafeteria]", {"refunds"})
    assert not ok and "cafeteria" in reason
    ok, reason = check_citations("Yes.", {"refunds"})
    assert not ok and "no source" in reason


# ------------------------------------------------------------------ answers


def test_unsupported_question_abstains_without_calling_the_model(retriever):
    result = answer(UNSUPPORTED, retriever, never_called)
    assert result.status == "abstained"
    assert result.text == ABSTAIN_TEXT


def test_valid_citation_is_answered(retriever):
    result = answer(SUPPORTED, retriever, lambda prompt: "Yes, within 30 days. [refunds]")
    assert result.status == "answered"
    assert result.cited_ids == ["refunds"]
    assert "refunds" in result.retrieved_ids


def test_citation_that_was_not_retrieved_is_rejected(retriever):
    result = answer(SUPPORTED, retriever, lambda prompt: "Yes. [subscriptions]")
    assert result.status == "rejected"
    assert result.text == "" and result.raw_reply  # reply withheld but kept for analysis
    assert "subscriptions" in result.reason


def test_reply_without_citation_is_rejected(retriever):
    assert answer(SUPPORTED, retriever, lambda prompt: "Yes.").status == "rejected"


def test_failed_generation_falls_back_to_the_best_passage(retriever):
    def broken(prompt):
        raise TimeoutError

    result = answer(SUPPORTED, retriever, broken)
    assert result.status == "fallback"
    assert result.text.endswith("[refunds]")


def test_simulated_generator_is_labelled_simulated(retriever):
    result = answer(SUPPORTED, retriever, SimulatedGenerator())
    assert result.status == "simulated"


def test_answerability_check_can_force_an_abstention(retriever):
    result = answer(SUPPORTED, retriever, never_called, answerable=lambda question, evidence: False)
    assert result.status == "abstained"
    assert "answerability" in result.reason


def test_the_prompt_sent_to_the_generator_contains_evidence_and_style(retriever):
    seen = []

    def spy(prompt):
        seen.append(prompt)
        return "Yes. [refunds]"

    style = [Chunk("response-style", "Style", 0, "Cite every claim.")]
    answer(SUPPORTED, retriever, spy, style_chunks=style)
    assert "[refunds] Standard purchases" in seen[0]
    assert "[response-style] Cite every claim." in seen[0]


# --------------------------------------------------------------------- groq


def test_groq_generator_needs_a_key_and_a_model(monkeypatch):
    monkeypatch.setattr("src.generation.load_dotenv", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        GroqGenerator()
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    with pytest.raises(RuntimeError, match="GROQ_MODEL"):
        GroqGenerator()


def test_groq_generator_names_its_client_and_explains_refusals(monkeypatch):
    import io
    import urllib.error

    monkeypatch.setattr("src.generation.load_dotenv", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    seen = {}

    def refuse(request, timeout=None):
        seen["headers"] = {k.lower(): v for k, v in request.header_items()}
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(b"error code: 1010"))

    monkeypatch.setattr("src.generation.urllib.request.urlopen", refuse)
    with pytest.raises(RuntimeError, match="HTTP 403: error code: 1010"):
        GroqGenerator()("hello")
    assert "python-urllib" not in seen["headers"]["user-agent"].lower()
    assert "test-key" not in seen["headers"]["user-agent"]


def test_groq_generator_waits_and_retries_after_a_rate_limit(monkeypatch):
    import io
    import json
    import urllib.error

    monkeypatch.setattr("src.generation.load_dotenv", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    sleeps, calls = [], []
    monkeypatch.setattr("src.generation.time.sleep", sleeps.append)

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": " ANSWERABLE "}}]}).encode()

    def limited_once(request, timeout=None):
        calls.append(json.loads(request.data))
        if len(calls) == 1:
            message = b'{"error":{"message":"Rate limit reached. Please try again in 6s."}}'
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, io.BytesIO(message))
        return Reply()

    monkeypatch.setattr("src.generation.urllib.request.urlopen", limited_once)
    assert GroqGenerator(max_tokens=256)("question") == "ANSWERABLE"
    assert len(calls) == 2
    assert sleeps == [7.0]
    assert calls[0]["reasoning_effort"] == "low" and calls[0]["include_reasoning"] is False


# ------------------------------------------------- review follow-ups


def test_check_citations_rejects_any_unknown_or_oddly_written_token():
    allowed = {"refunds", "shipping"}
    for reply in ("Yes [refunds] [Cafeteria]", "Yes [refunds, shipping]", "Yes [Refunds]"):
        assert not check_citations(reply, allowed)[0]


def test_a_model_chosen_abstention_counts_as_an_abstention(retriever):
    reply = "The approved material is insufficient. Escalate for manual review."
    result = answer(SUPPORTED, retriever, lambda prompt: reply)
    assert result.status == "abstained" and result.text == ABSTAIN_TEXT and result.raw_reply == reply


def test_a_failing_gate_is_visible_and_the_threshold_decides(retriever):
    def broken_gate(question, evidence):
        raise RuntimeError("gate down")

    result = answer(SUPPORTED, retriever, lambda prompt: "Yes. [refunds]", answerable=broken_gate)
    assert result.status == "answered" and "check failed" in result.reason


def test_groq_generator_wraps_unreadable_replies_and_hides_the_key(monkeypatch):
    import io
    import urllib.error

    monkeypatch.setattr("src.generation.load_dotenv", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "secret-key-123")
    monkeypatch.setenv("GROQ_MODEL", "test-model")

    class Unreadable:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"not json"

    monkeypatch.setattr("src.generation.urllib.request.urlopen", lambda request, timeout=None: Unreadable())
    with pytest.raises(RuntimeError, match="could not be used"):
        GroqGenerator()("hello")

    def echo_key(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b"bad key secret-key-123"))

    monkeypatch.setattr("src.generation.urllib.request.urlopen", echo_key)
    with pytest.raises(RuntimeError) as caught:
        GroqGenerator()("hello")
    assert "secret-key-123" not in str(caught.value) and "[redacted]" in str(caught.value)


def test_a_key_split_by_the_cut_is_still_redacted(monkeypatch):
    import io
    import urllib.error

    monkeypatch.setenv("GROQ_API_KEY", "secret-key-123")
    monkeypatch.setenv("GROQ_MODEL", "test-model")

    def long_body(request, timeout=None):
        body = b"x" * 295 + b"secret-key-123 and more text"
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(body))

    monkeypatch.setattr("src.generation.urllib.request.urlopen", long_body)
    with pytest.raises(RuntimeError) as caught:
        GroqGenerator()("hello")
    assert "secre" not in str(caught.value)


def test_the_hybrid_needs_a_real_adapter_folder(monkeypatch, tmp_path):
    from src.generation import LocalGenerator

    for value in ("", str(tmp_path), str(tmp_path / "missing")):
        monkeypatch.setenv("ADAPTER_PATH", value)
        with pytest.raises(RuntimeError, match="ADAPTER_PATH"):
            LocalGenerator.from_env(with_adapter=True)

