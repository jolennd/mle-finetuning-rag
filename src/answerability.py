"""Second check after the dense threshold: does the evidence answer THIS question?

The dense score says "this passage is about the same topic". A near-miss question is
about the same topic but asks for a fact the passage never states. These gates read the
question and the evidence together and decide whether the specific fact is there.

Two gates with the same interface, so they can be compared side by side:

  QAGate    a local extractive question-answering model that can say "no answer"
            (no key, same result every time; compared on the tuning set and not adopted)
  LLMGate   a hosted model (Groq) that is asked to judge answerability
            (needs GROQ_API_KEY and GROQ_MODEL; the gate the main system uses)

Each gate has judge(question, evidence) -> GateDecision, and can be called directly
(gate(question, evidence) -> bool), which is the hook that generation.answer() accepts.
"""

from dataclasses import dataclass

QA_MODEL = "deepset/roberta-base-squad2"  # a smaller option: deepset/minilm-uncased-squad2
MAX_SPAN_TOKENS = 30


@dataclass(frozen=True)
class GateDecision:
    answerable: bool
    detail: str  # a short, human-readable reason for the analysis tables


def evidence_text(evidence):
    """The retrieved passages as one text block, in score order."""
    return " ".join(item.chunk.text for item in evidence)


# ------------------------------------------------------------------ QA gate


class SquadSpanScorer:
    """Finds the best answer span in a context, and the model's 'no answer' score.

    This is the usual SQuAD 2.0 rule: compare the best span's score with the score of
    the empty answer (the first token). It returns (span text, span score, null score).
    """

    def __init__(self, model_name=QA_MODEL):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name).eval()

    def __call__(self, question, context):
        inputs = self.tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation="only_second",
            max_length=384,
            return_offsets_mapping=True,
        )
        offsets = inputs.pop("offset_mapping")[0].tolist()
        context_positions = [i for i, seq in enumerate(inputs.sequence_ids(0)) if seq == 1]
        with self.torch.no_grad():
            output = self.model(**inputs)
        start, end = output.start_logits[0], output.end_logits[0]
        null_score = float(start[0] + end[0])
        best_score, best_span = float("-inf"), (0, 0)
        for i in context_positions:
            for j in context_positions:
                if i <= j < i + MAX_SPAN_TOKENS:
                    score = float(start[i] + end[j])
                    if score > best_score:
                        best_score, best_span = score, (i, j)
        first, last = best_span
        text = context[offsets[first][0] : offsets[last][1]]
        return text, best_score, null_score


class QAGate:
    """Answerable when the best span beats the 'no answer' score by more than min_margin.

    A larger min_margin makes the gate stricter. Choose it on the calibration half.
    """

    name = "local QA gate"

    def __init__(self, scorer=None, min_margin=0.0):
        self.scorer = scorer or SquadSpanScorer()
        self.min_margin = min_margin

    def judge(self, question, evidence):
        span, span_score, null_score = self.scorer(question, evidence_text(evidence))
        margin = span_score - null_score
        decision = margin > self.min_margin
        detail = f"span '{span[:45]}' margin {margin:+.1f}"
        return GateDecision(answerable=decision, detail=detail)

    def __call__(self, question, evidence):
        return self.judge(question, evidence).answerable


# ----------------------------------------------------------------- LLM gate

JUDGE_INSTRUCTION = (
    "You check whether policy passages answer a support question.\n"
    "The question is ANSWERABLE only if the passages state the specific fact needed to answer it. "
    "Passages that are on the same topic but do not state that fact are NOT_ANSWERABLE. "
    "Do not use outside knowledge.\n"
    "Reply with exactly one word: ANSWERABLE or NOT_ANSWERABLE."
)


def judge_prompt(question, evidence):
    passages = "\n".join(f"[{item.chunk.doc_id}] {item.chunk.text}" for item in evidence)
    return f"{JUDGE_INSTRUCTION}\n\nPassages:\n{passages}\n\nQuestion: {question}\nVerdict:"


def parse_verdict(reply):
    """ANSWERABLE or NOT_ANSWERABLE. Anything unclear counts as not answerable."""
    word = reply.strip().upper().replace(" ", "_")
    if word.startswith("NOT_ANSWERABLE") or word.startswith("NOT"):
        return False, "NOT_ANSWERABLE"
    if word.startswith("ANSWERABLE"):
        return True, "ANSWERABLE"
    return False, f"unclear reply: {reply.strip()[:30]}"


class LLMGate:
    """Asks a language model for the verdict. The model is any callable prompt -> reply,
    for example generation.GroqGenerator(max_tokens=256). Only synthetic policy text and
    questions are sent."""

    name = "Groq LLM gate"

    def __init__(self, model):
        self.model = model

    def judge(self, question, evidence):
        answerable, label = parse_verdict(self.model(judge_prompt(question, evidence)))
        return GateDecision(answerable=answerable, detail=label)

    def __call__(self, question, evidence):
        return self.judge(question, evidence).answerable
