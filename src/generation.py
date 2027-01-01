"""Turn retrieved evidence into a checked answer. Both systems use this same path.

    question -> retrieve -> (threshold, optional answerability check) -> prompt
             -> generator -> citation check -> Answer with a visible status

Baseline RAG and hybrid RAG + LoRA call exactly the same `answer()` function. The only
difference is the generator they pass in: the base model, or the base model with the
adapter loaded.

Statuses:
  answered   the generator replied and every cited source was retrieved
  abstained  the evidence was too weak (or failed the answerability check); no model call
  rejected   the generator replied, but it cited nothing or cited a source that was not
             retrieved, so the reply is withheld
  simulated  same as answered, but the reply came from a stand-in generator (dry runs)
  fallback   the generator failed; the best retrieved sentence is returned with its citation
"""

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from src.data_validation import ABSTAIN_PHRASE, normalize
from src.retrieval import KNOWLEDGE_BASE_DIR, chunk_document

STYLE_DOC = "response-style"
ABSTAIN_TEXT = "The approved material is insufficient to answer this question. Escalate for manual review."
INSTRUCTION = "Answer using only the context. Start with the direct answer, then the next action. Cite source IDs in square brackets."


# ------------------------------------------------------------------- prompt


def format_prompt(context, question):
    """The one prompt layout. Training must serialize its examples with this function too,
    so the adapter sees the same layout at training time and at answer time."""
    return f"{INSTRUCTION}\n\nContext:\n{context}\n\nQuestion: {question}"


def context_lines(chunks):
    """Render chunks the way the training examples do: one "[source-id] text" line each."""
    return "\n".join(f"[{chunk.doc_id}] {chunk.text}" for chunk in chunks)


def load_style_chunks(directory=KNOWLEDGE_BASE_DIR):
    """The style guide is not searched, but its rules go into every prompt, as in training."""
    path = Path(directory) / f"{STYLE_DOC}.md"
    return chunk_document(STYLE_DOC, path.read_text(encoding="utf-8"))


def build_prompt(question, evidence, style_chunks=()):
    chunks = [item.chunk for item in evidence] + list(style_chunks)
    return format_prompt(context_lines(chunks), question)


# ---------------------------------------------------------------- citations


def extract_citations(text):
    """Every bracketed token in the reply, in order, without repeats. Unknown or oddly
    written tokens such as [Refunds] or [a, b] are kept, so the check can reject them."""
    seen = []
    for token in re.findall(r"\[([^\[\]]*)\]", text):
        token = token.strip()
        if token and token not in seen:
            seen.append(token)
    return seen


def is_abstention(text):
    """True when the reply says the approved material is insufficient. No citation is needed."""
    return ABSTAIN_PHRASE in normalize(text)


def check_citations(text, retrieved_ids):
    """Return (ok, reason). The reply needs at least one citation, and every bracketed
    token must be a source that was retrieved."""
    cited = extract_citations(text)
    if not cited:
        return False, "the reply cites no source"
    invented = [source for source in cited if source not in retrieved_ids]
    if invented:
        return False, "the reply cites sources that were not retrieved: " + ", ".join(invented)
    return True, ""


# ------------------------------------------------------------------ results


@dataclass
class Answer:
    question: str
    status: str  # answered, abstained, rejected, simulated or fallback
    text: str  # what the user would see; empty when the reply was rejected
    reason: str = ""
    retrieved_ids: list = field(default_factory=list)
    cited_ids: list = field(default_factory=list)
    raw_reply: str = ""  # the generator's reply, kept for analysis even when rejected
    latency_seconds: float = 0.0


def answer(question, retriever, generator, style_chunks=(), answerable=None):
    """Answer one question.

    generator    a callable: prompt text in, reply text out
    answerable   optional second check, a callable (question, evidence) -> bool. It is the
                 hook for the QA-model or LLM gate. Leave it out to use the threshold only.
    """
    started = time.perf_counter()

    def finish(**fields):
        return Answer(question=question, latency_seconds=time.perf_counter() - started, **fields)

    result = retriever.retrieve(question)
    retrieved_ids = sorted({item.chunk.doc_id for item in result.evidence})
    if not result.supported:
        return finish(status="abstained", text=ABSTAIN_TEXT, reason="no retrieved chunk passed the evidence threshold")
    gate_note = ""
    if answerable is not None:
        try:
            verdict = answerable(question, result.evidence)
        except Exception as error:  # a failed check must not crash the run, and must stay visible
            verdict = True
            gate_note = f"answerability check failed ({type(error).__name__}); the evidence threshold alone decided"
        if not verdict:
            return finish(
                status="abstained",
                text=ABSTAIN_TEXT,
                reason="the answerability check found no answer in the evidence",
                retrieved_ids=retrieved_ids,
            )

    def note(reason=""):
        return "; ".join(part for part in (reason, gate_note) if part)

    prompt = build_prompt(question, result.evidence, style_chunks)
    try:
        reply = generator(prompt)
    except Exception as error:  # a failed model call must not crash the whole run
        best = result.evidence[0].chunk
        return finish(
            status="fallback",
            text=f"{best.text} [{best.doc_id}]",
            reason=note(f"generation failed ({type(error).__name__}); returned the best retrieved passage"),
            retrieved_ids=retrieved_ids,
            cited_ids=[best.doc_id],
        )

    if is_abstention(reply):
        return finish(
            status="abstained",
            text=ABSTAIN_TEXT,
            reason=note("the model chose to abstain"),
            retrieved_ids=retrieved_ids,
            raw_reply=reply,
        )
    ok, reason = check_citations(reply, set(retrieved_ids))
    cited = extract_citations(reply)
    if not ok:
        return finish(status="rejected", text="", reason=note(reason), retrieved_ids=retrieved_ids, cited_ids=cited, raw_reply=reply)
    status = "simulated" if getattr(generator, "simulated", False) else "answered"
    return finish(status=status, text=reply, reason=note(), retrieved_ids=retrieved_ids, cited_ids=cited, raw_reply=reply)


# --------------------------------------------------------------- generators


class SimulatedGenerator:
    """A stand-in for dry runs and tests. It quotes the first context line it is given."""

    simulated = True

    def __call__(self, prompt):
        first_line = prompt.split("Context:\n", 1)[1].splitlines()[0]
        source = re.match(r"\[([a-z0-9-]+)\]", first_line).group(1)
        return f"{first_line.split('] ', 1)[1]} [{source}]"


class LocalGenerator:
    """SmolLM2 (or the configured base model), optionally with the LoRA adapter loaded.

    Greedy decoding keeps the baseline and hybrid runs comparable and repeatable.
    """

    def __init__(self, base_model, revision="", adapter_path="", max_new_tokens=80):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision or None)
        # Full precision, as in training, so the baseline and the adapter run the same way.
        model = AutoModelForCausalLM.from_pretrained(base_model, revision=revision or None, dtype=torch.float32)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        self.model = model.eval()

    @classmethod
    def from_env(cls, with_adapter):
        load_dotenv()
        adapter = os.getenv("ADAPTER_PATH", "")
        if with_adapter and not (adapter and (Path(adapter) / "adapter_config.json").is_file()):
            # Never fall back to the base model: the hybrid system must really carry the adapter.
            raise RuntimeError(f"ADAPTER_PATH must point to a saved adapter folder (adapter_config.json). Got: {adapter!r}")
        return cls(
            base_model=os.getenv("BASE_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct"),
            revision=os.getenv("BASE_MODEL_REVISION", ""),
            adapter_path=os.getenv("ADAPTER_PATH", "") if with_adapter else "",
            max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "80")),
        )

    def __call__(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        with self.torch.no_grad():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def retry_delay(detail, headers=None):
    """Seconds to wait after a rate-limit reply: its own hint, plus a second of margin."""
    try:
        hinted = float(headers.get("Retry-After")) if headers else None
    except (TypeError, ValueError):
        hinted = None
    if hinted is None:
        found = re.search(r"try again in ([0-9.]+)\s*(ms|s)", detail)
        if found:
            hinted = float(found.group(1)) / (1000 if found.group(2) == "ms" else 1)
    return (hinted if hinted is not None else 6.0) + 1.0


class GroqGenerator:
    """A larger hosted model, for a clearly labelled reference experiment only.

    It cannot load the local adapter, so it is NOT one of the two systems that are
    compared. The key comes from GROQ_API_KEY in .env. The key is never printed or stored.
    Only the question and the policy text are sent; never real customer data.
    """

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model="", max_tokens=200, timeout=30, min_interval=0.0, max_retries=5):
        load_dotenv()
        self.api_key = os.getenv("GROQ_API_KEY", "")
        self.model = model or os.getenv("GROQ_MODEL", "")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env.")
        if not self.model:
            raise RuntimeError("GROQ_MODEL is not set. Add the model id to .env.")
        self.max_tokens = max_tokens
        self.timeout = timeout
        # Seconds to keep between calls. The free tier allows about 10 requests a minute.
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last_call = None

    def _body(self, prompt):
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if "gpt-oss" in self.model:
            # A reasoning model spends tokens on thinking before it answers. Keep that short
            # and keep it out of the reply, or a small token limit leaves an empty answer.
            body["reasoning_effort"] = "low"
            body["include_reasoning"] = False
        return json.dumps(body).encode()

    def __call__(self, prompt):
        body = self._body(prompt)
        for attempt in range(self.max_retries + 1):
            if self.min_interval and self._last_call is not None:
                wait = self.min_interval - (time.monotonic() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
            self._last_call = time.monotonic()
            request = urllib.request.Request(
                self.URL,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    # The default Python user agent is often refused with HTTP 403 by the
                    # service's firewall, so name the client explicitly.
                    "User-Agent": "mle-finetuning-rag/0.1",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as error:
                # The reply body explains the refusal and never contains the key.
                detail = error.read().decode("utf-8", errors="replace").replace(self.api_key, "[redacted]")[:300]
                if error.code == 429 and attempt < self.max_retries:
                    time.sleep(retry_delay(detail, error.headers))
                    continue
                raise RuntimeError(f"Groq returned HTTP {error.code}: {detail}") from None
            except urllib.error.URLError as error:
                raise RuntimeError(f"Could not reach Groq: {str(error.reason).replace(self.api_key, '[redacted]')}") from None
            except (TimeoutError, json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
                raise RuntimeError(f"Groq reply could not be used ({type(error).__name__})") from None
