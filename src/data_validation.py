"""Validate the data layers before any training or retrieval work.

Three layers must stay separate:
  - training examples  (data/training/instruction_examples.jsonl)
  - evaluation cases   (data/evaluation/cases.json, the final test)
  - tuning cases       (data/tuning/cases.json, used to choose the threshold)

Every check returns a list of plain-English problems. An empty list means the
check passed. Nothing here changes any data file.

Run it from the project root:
    uv run python -m src.data_validation
"""

import json
import re
from pathlib import Path

DATA_DIR = Path("data")
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
TRAINING_PATH = DATA_DIR / "training" / "instruction_examples.jsonl"
EVALUATION_PATH = DATA_DIR / "evaluation" / "cases.json"
TUNING_PATH = DATA_DIR / "tuning" / "cases.json"

# A reply that says the approved material is insufficient is an abstention. It needs no citation.
ABSTAIN_PHRASE = "approved material is insufficient"

TRAINING_FIELDS = ["id", "context", "question", "answer", "reference_ids"]
CASE_FIELDS = [
    "id",
    "question",
    "expected_sources",
    "required_terms",
    "forbidden_terms",
    "should_abstain",
]


# ---------------------------------------------------------------- loading


def load_knowledge_base(directory=KNOWLEDGE_BASE_DIR):
    """Return {document id: text}. The id is the file name without '.md'."""
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(Path(directory).glob("*.md"))}


def load_training(path=TRAINING_PATH):
    """Return the training examples (one JSON object per line)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_cases(path):
    """Return evaluation or tuning cases. Accepts a list or {'cases': [...]}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["cases"] if isinstance(data, dict) else data


# ----------------------------------------------------------------- helpers


def normalize(text):
    """Lowercase and collapse punctuation and spacing, for comparing questions."""
    return re.sub(r"\W+", " ", text.lower()).strip()


def collapse_spaces(text):
    """Collapse whitespace only, so a quote can be found even across line breaks."""
    return re.sub(r"\s+", " ", text).strip()


def find_duplicates(values):
    """Return the values that appear more than once."""
    seen, duplicates = set(), set()
    for value in values:
        (duplicates if value in seen else seen).add(value)
    return sorted(duplicates)


# ------------------------------------------------------------------ checks


def validate_training(examples, kb_ids):
    """Each training example needs its fields, known sources, and valid citations."""
    problems = []
    for duplicate in find_duplicates([e.get("id") for e in examples]):
        problems.append(f"training: duplicate id {duplicate}")
    for example in examples:
        name = example.get("id", "<no id>")
        for field in TRAINING_FIELDS:
            if not example.get(field):
                problems.append(f"{name}: missing {field}")
        reference_ids = set(example.get("reference_ids", []))
        for source in sorted(reference_ids - set(kb_ids)):
            problems.append(f"{name}: reference_ids has unknown source {source}")
        # The answer cites sources in square brackets, for example [refunds]. Every bracket
        # token counts, so a misspelt one such as [Refunds] is reported and not ignored.
        answer_text = example.get("answer", "")
        cited = {token.strip() for token in re.findall(r"\[([^\[\]]*)\]", answer_text)}
        for source in sorted(cited - set(kb_ids)):
            problems.append(f"{name}: answer cites unknown source {source}")
        for source in sorted(cited - reference_ids):
            problems.append(f"{name}: answer cites {source}, which is not in reference_ids")
        if not cited and ABSTAIN_PHRASE not in normalize(answer_text):
            problems.append(f"{name}: answer has no citation and is not an abstention")
    return problems


def validate_cases(cases, kb_ids, layer):
    """Shared checks for evaluation and tuning cases."""
    problems = []
    for duplicate in find_duplicates([c.get("id") for c in cases]):
        problems.append(f"{layer}: duplicate id {duplicate}")
    for case in cases:
        name = case.get("id", "<no id>")
        for field in CASE_FIELDS:
            if field not in case:
                problems.append(f"{name}: missing {field}")
        if "should_abstain" in case and not isinstance(case["should_abstain"], bool):
            problems.append(f"{name}: should_abstain must be true or false, not text")
        if not case.get("question"):
            problems.append(f"{name}: empty question")
        for source in case.get("expected_sources", []):
            if source not in kb_ids:
                problems.append(f"{name}: expected source {source} is not in the knowledge base")
        if case.get("should_abstain"):
            # An unsupported question has no approved answer, so nothing to grade against.
            for field in ("expected_sources", "required_terms"):
                if case.get(field):
                    problems.append(f"{name}: should_abstain is true but {field} is not empty")
        elif not case.get("expected_sources") or not case.get("required_terms"):
            problems.append(f"{name}: supported case needs expected_sources and required_terms")
    return problems


def validate_tuning(cases, kb_texts):
    """Extra rules for the tuning set: 1 to 3 terms, and verbatim source quotes."""
    problems = []
    all_text = [collapse_spaces(text) for text in kb_texts.values()]
    for case in cases:
        name = case.get("id", "<no id>")
        if case.get("should_abstain"):
            continue
        terms = case.get("required_terms", [])
        if not 1 <= len(terms) <= 3:
            problems.append(f"{name}: needs 1 to 3 required_terms, has {len(terms)}")
        question = case.get("question", "").lower()
        for term in terms:
            # A term may list alternatives like "a|b". If any alternative is in the
            # question, a model could pass just by repeating the question.
            if any(alt.strip().lower() in question for alt in term.split("|")):
                problems.append(f"{name}: required term '{term}' already appears in the question")
        quote = case.get("source_quote", "")
        if not quote:
            problems.append(f"{name}: supported case needs a source_quote")
        # A quote may hold more than one sentence, so check it sentence by sentence.
        for sentence in re.split(r"(?<=[.!?])\s+", collapse_spaces(quote)):
            if sentence and not any(sentence in text for text in all_text):
                problems.append(f"{name}: quote is not verbatim in the knowledge base: {sentence}")
    return problems


def validate_separation(training, evaluation, tuning):
    """The layers must not share ids, and no case may reuse a training question."""
    problems = []
    layers = {"training": training, "evaluation": evaluation, "tuning": tuning}
    ids = {name: {row.get("id") for row in rows} for name, rows in layers.items()}
    for first, second in (("training", "evaluation"), ("training", "tuning"), ("evaluation", "tuning")):
        for shared in sorted(ids[first] & ids[second]):
            problems.append(f"id {shared} appears in both {first} and {second}")
    training_questions = {normalize(row.get("question", "")) for row in training}
    for layer in ("evaluation", "tuning"):
        for case in layers[layer]:
            if normalize(case.get("question", "")) in training_questions:
                problems.append(f"{case.get('id', '<no id>')}: {layer} question equals a training question")
    # Which tuning case matches the final test is withheld on purpose. Naming it would let
    # the final test steer edits to the tuning set. Find it in a private audit and disclose it.
    evaluation_questions = {normalize(row.get("question", "")) for row in evaluation}
    matches = [case for case in tuning if normalize(case.get("question", "")) in evaluation_questions]
    if matches:
        problems.append(f"{len(matches)} tuning question(s) equal a final-test question (ids withheld on purpose)")
    return problems


def is_final_test(path):
    """True when `path` is the final test: the same file after resolving links and relative
    paths, a path with "evaluation" in it, or a copy that shares ids or questions with it.
    The analysis commands refuse such files. Only ids and questions are compared, in memory."""
    resolved = Path(path).resolve()
    if resolved == Path(EVALUATION_PATH).resolve() or "evaluation" in resolved.as_posix().lower():
        return True
    try:
        final = load_cases(EVALUATION_PATH)
        rows = load_cases(resolved)
    except (OSError, ValueError):
        return False
    final_ids = {row.get("id") for row in final}
    final_questions = {normalize(row.get("question", "")) for row in final}
    return any(
        row.get("id") in final_ids or normalize(row.get("question", "")) in final_questions for row in rows
    )


def validate_all():
    """Run every check on the real files. Returns {check name: [problems]}."""
    kb_texts = load_knowledge_base()
    kb_ids = set(kb_texts)
    training = load_training()
    evaluation = load_cases(EVALUATION_PATH)
    tuning = load_cases(TUNING_PATH)
    return {
        "training": validate_training(training, kb_ids),
        "evaluation": validate_cases(evaluation, kb_ids, "evaluation"),
        "tuning": validate_cases(tuning, kb_ids, "tuning") + validate_tuning(tuning, kb_texts),
        "separation": validate_separation(training, evaluation, tuning),
    }


if __name__ == "__main__":
    results = validate_all()
    for check, problems in results.items():
        print(f"{check}: {'OK' if not problems else f'{len(problems)} problem(s)'}")
        for problem in problems:
            print(f"  - {problem}")
    raise SystemExit(1 if any(results.values()) else 0)
