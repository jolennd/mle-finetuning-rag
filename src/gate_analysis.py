"""Compare the answerability gates side by side on the TUNING cases.

For every case the dense threshold runs first. Only cases that pass it reach a gate.
Three decision rules are then compared against the truth (supported or unsupported):

  dense only          abstain when the best dense score is below the threshold
  dense + QA gate     ...and abstain when the local QA model finds no answer
  dense + Groq gate   ...and abstain when the Groq judge says NOT_ANSWERABLE

Never run this on the final test. Use the calibration half to compare the rules, then the
probe half once for the rule you choose.

    uv run python -m src.gate_analysis                 # local QA gate only (no key)
    uv run python -m src.gate_analysis --groq          # QA gate and Groq gate side by side
"""

from dataclasses import replace

import click

from src.data_validation import TUNING_PATH, is_final_test, load_cases
from src.evaluation import DENSE_THRESHOLD
from src.retrieval import RetrievalConfig, Retriever, SentenceEmbedder, load_chunks
from src.retrieval_analysis import STYLE_DOC, split_tuning


def run_gates(retriever, cases, gates):
    """One row per case. A gate runs only when the dense threshold passed."""
    rows = []
    for case in cases:
        result = retriever.retrieve(case["question"])
        row = {
            "id": case["id"],
            "supported": not case["should_abstain"],
            "dense": result.best_score,
            "layer1": result.supported,
            "gates": {},
        }
        if result.supported:
            for name, gate in gates.items():
                row["gates"][name] = gate.judge(case["question"], result.evidence)
        rows.append(row)
    return rows


def decisions(row):
    """Predicted 'supported' for each decision rule."""
    rules = {"dense only": row["layer1"]}
    for name, decision in row["gates"].items():
        rules[f"dense + {name}"] = row["layer1"] and decision.answerable
    # A gate that did not run (layer 1 abstained) agrees with the abstention.
    return rules


def summarize(rows, gate_names):
    """Correct decisions and the cases each rule got wrong."""
    names = ["dense only"] + [f"dense + {name}" for name in gate_names]
    summary = {}
    for name in names:
        wrong_support, missed_support, correct = [], [], 0
        for row in rows:
            predicted = decisions_for(row, name)
            if predicted == row["supported"]:
                correct += 1
            elif predicted:
                wrong_support.append(row["id"])  # answered a question it should refuse
            else:
                missed_support.append(row["id"])  # refused a question it should answer
        summary[name] = {
            "correct": correct,
            "total": len(rows),
            "answered_but_should_refuse": wrong_support,
            "refused_but_should_answer": missed_support,
        }
    return summary


def decisions_for(row, rule_name):
    if rule_name == "dense only":
        return row["layer1"]
    gate_name = rule_name.removeprefix("dense + ")
    decision = row["gates"].get(gate_name)
    return row["layer1"] and decision is not None and decision.answerable


def print_report(rows, gate_names):
    print("\nper case (truth, dense score, layer 1, gate verdicts):")
    for row in rows:
        truth = "supported  " if row["supported"] else "unsupported"
        layer1 = "pass " if row["layer1"] else "below"
        verdicts = "; ".join(
            f"{name}: {'yes' if d.answerable else 'NO '} ({d.detail})" for name, d in row["gates"].items()
        )
        print(f"  {truth} {row['id']}  dense {row['dense']:.2f} {layer1}  {verdicts}")
    print("\nsummary:")
    for name, info in summarize(rows, gate_names).items():
        print(f"  {name}: {info['correct']}/{info['total']} correct")
        print(f"      answered but should refuse: {', '.join(info['answered_but_should_refuse']) or 'none'}")
        print(f"      refused but should answer:  {', '.join(info['refused_but_should_answer']) or 'none'}")


@click.command()
@click.option("--cases", "cases_path", default=str(TUNING_PATH), help="Tuning cases file.")
@click.option("--half", type=click.Choice(["calibration", "probe"]), default="calibration", show_default=True)
@click.option("--top-k", default=3, show_default=True)
@click.option("--dense-threshold", type=float, default=DENSE_THRESHOLD, show_default=True, help="The registered threshold, not MIN_SCORE from .env.")
@click.option("--qa-margin", type=float, default=0.0, show_default=True, help="Higher means a stricter QA gate.")
@click.option("--groq", "use_groq", is_flag=True, help="Also run the Groq gate (needs GROQ_API_KEY and GROQ_MODEL).")
def main(cases_path, half, top_k, dense_threshold, qa_margin, use_groq):
    """Compare dense only, dense + QA gate and dense + Groq gate on the tuning set."""
    if is_final_test(cases_path):
        raise click.UsageError("Never run this analysis on the final test. Use the tuning cases.")
    from src.answerability import LLMGate, QAGate
    from src.generation import GroqGenerator

    calibration, probe = split_tuning(load_cases(cases_path))
    chosen = calibration if half == "calibration" else probe
    config = replace(RetrievalConfig.from_env(), top_k=top_k)
    if dense_threshold is not None:
        config = replace(config, min_score=dense_threshold)
    embed = SentenceEmbedder(config.embedding_model, config.embedding_revision)
    retriever = Retriever(load_chunks(exclude_ids=(STYLE_DOC,)), embed, config)

    gates = {QAGate.name: QAGate(min_margin=qa_margin)}
    if use_groq:
        groq = GroqGenerator(max_tokens=256, min_interval=6.5)  # about 10 requests a minute
        try:
            groq("Reply with the single word OK.")  # one harmless call, no case data
            gates[LLMGate.name] = LLMGate(groq)
        except RuntimeError as error:
            print(f"Groq gate skipped: {error}")
    print(f"{half} half, {len(chosen)} cases, dense threshold {config.min_score}, QA margin {qa_margin}")
    print_report(run_gates(retriever, chosen, gates), list(gates))


if __name__ == "__main__":
    main()
