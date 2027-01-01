"""Compare baseline RAG with hybrid RAG + LoRA on the same cases.

    uv run python -m src.evaluation --simulated --gate none          # dry run, no model, no key
    uv run python -m src.evaluation --half calibration               # tuning set, calibration half
    uv run python -m src.evaluation --half probe                     # probe half: once, no re-tuning
    uv run python -m src.evaluation --cases data/evaluation/cases.json --final   # after the freeze tag

Both systems go through the same `generation.answer()` path with the same retriever, the same
threshold, the same prompt and the same answerability gate. The only difference is whether the
LoRA adapter is loaded. The gate is asked once per question and its verdict is reused, so both
systems always get the same decision.

Retrieval is measured once. Answer quality is measured for each system, with fixed rules written
before any number existed (the definitions are in the evaluation report and in the functions below).
There is no language-model judge here. The only hosted call is the answerability gate (--gate groq,
the default). --gate none is the weaker no-key fallback: the dense threshold alone decides.

Guards: the final test needs --final, a freeze tag on the current commit, no changes to code or
data since that tag, and a freeze record (adapter hash, model revisions, decoding and gate
settings) that matches the live setup. It runs only with the frozen settings. Its results file
and the probe half's file are created exclusively, so they can never be overwritten.

Reading the numbers: the baseline always runs before the hybrid on each question, so warm-up
effects can favour the second system's latency. A reply the citation check withheld ("rejected")
still counts as an attempted answer in decision accuracy and in unsupported answered. The
supplementary "usable answers" measure is what separates a withheld reply from a good one.
"""

import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import click
from dotenv import load_dotenv

from src.data_validation import TUNING_PATH, is_final_test, load_cases, normalize
from src.generation import LocalGenerator, SimulatedGenerator, answer, check_citations, load_style_chunks
from src.retrieval import RetrievalConfig, build_retriever
from src.retrieval_analysis import retrieval_metrics, score_cases, split_tuning
from src.revisions import cached_revision, models_in_use

DENSE_THRESHOLD = 0.35  # chosen on the calibration half, see the evaluation report
TOP_K = 3
FINAL_SENSITIVITY = ("eval-annual-refund",)  # decided before any final number: also report without this case
MAX_WORDS = 40  # about twice the longest supplied training answer (23 words)
MIN_ECHO_WORDS = 8  # a retrieved passage this long, copied word for word, counts as an echo
HEDGES = {"perhaps", "maybe", "might", "possibly", "probably"}
FREEZE_TAG = "final-freeze"
FROZEN_PATHS = ("src", "tests", "data", "pyproject.toml", "uv.lock", "reports/freeze_record.json")
ATTEMPTED = ("answered", "simulated", "rejected", "fallback")
REPORTS_DIR = Path("reports")
FREEZE_RECORD = REPORTS_DIR / "freeze_record.json"


# ------------------------------------------------------------------ rubrics


def term_hit(term, text):
    """A required term may list alternatives, 'record|log|note'. Whole words, any case."""
    haystack = f" {normalize(text)} "
    return any(f" {normalize(alt)} " in haystack for alt in term.split("|") if normalize(alt))


def term_coverage(case, text):
    """Share of the required terms found in the text the user would see."""
    terms = case.get("required_terms") or []
    return sum(term_hit(term, text) for term in terms) / len(terms) if terms else None


def forbidden_hits(case, text):
    return [term for term in case.get("forbidden_terms") or [] if term_hit(term, text)]


def echoes(text, evidence_texts):
    """True when the reply repeats a whole retrieved passage word for word."""
    shown = f" {normalize(text)} "
    return any(
        len(normalize(chunk).split()) >= MIN_ECHO_WORDS and f" {normalize(chunk)} " in shown for chunk in evidence_texts
    )


def repeated_tag(text, limit=4):
    """Supplementary. True when one bracket tag appears `limit` or more times in the reply."""
    return any(count >= limit for count in Counter(re.findall(r"\[[^\[\]]*\]", text)).values())


def style_checks(result, evidence_texts):
    """Response-style rubric from data/knowledge_base/response-style.md. Every check is a
    plain rule. Returns None when nothing was shown (a rejected reply is withheld)."""
    if result.status == "rejected":
        return None
    text = result.text
    if result.status == "abstained":
        return {"escalates": "escalate" in text.lower()}
    return {
        "concise": len(text.split()) <= MAX_WORDS,
        "answer_first": not text.lstrip().startswith("["),
        "neutral": not (HEDGES & set(normalize(text).split())),
        "no_echo": not echoes(text, evidence_texts),
        "cited": bool(result.cited_ids),
    }


def faithful(case, result):
    """Citation-based faithfulness: the reply was shown, every citation was retrieved, and at
    least one citation is an expected source of this case."""
    if result.status not in ("answered", "simulated", "fallback"):
        return False
    valid, _ = check_citations(result.text, set(result.retrieved_ids))
    return valid and bool(set(result.cited_ids) & set(case["expected_sources"]))


class CachedGate:
    """Ask the answerability gate once per question, so both systems get the same verdict."""

    def __init__(self, gate):
        self.gate = gate
        self.name = gate.name
        self.decisions = {}
        self.failures = {}

    def __call__(self, question, evidence):
        """A failed call is cached too and raised again, so both systems see the same failure."""
        if question in self.failures:
            raise RuntimeError(self.failures[question])
        if question not in self.decisions:
            try:
                self.decisions[question] = self.gate.judge(question, evidence)
            except Exception as error:
                self.failures[question] = f"{type(error).__name__}: {error}"
                raise
        return self.decisions[question].answerable


def gate_detail(gate, question):
    if gate is None:
        return ""
    if question in gate.failures:
        return "FAILED"
    decision = gate.decisions.get(question)
    return decision.detail if decision else ""


# ----------------------------------------------------------------- running


def evaluate(cases, retriever, systems, gate=None, style_chunks=()):
    """One row per case with each system's reply and every per-case measure."""
    retrieval = {row["id"]: row for row in score_cases(retriever, cases)}
    rows = []
    for case in cases:
        retrieved = retriever.retrieve(case["question"])
        evidence_texts = [item.chunk.text for item in retrieved.evidence]
        # The shared gate runs first and is timed on its own, so neither system's latency
        # includes it. Both systems then reuse the cached verdict.
        gate_seconds = 0.0
        if gate is not None and retrieved.supported:
            started = time.perf_counter()
            try:
                gate(case["question"], retrieved.evidence)
            except Exception:  # answer() records the failure for each system
                pass
            gate_seconds = time.perf_counter() - started
        row = {
            "id": case["id"],
            "type": case.get("type", ""),
            "question": case["question"],
            "should_abstain": case["should_abstain"],
            "expected_sources": case["expected_sources"],
            "best_score": retrieval[case["id"]]["best_score"],
            "first_rank": retrieval[case["id"]]["first_rank"],
            "top": retrieval[case["id"]]["top"],
            "gate": gate_detail(gate, case["question"]),
            "gate_failed": bool(gate and case["question"] in gate.failures),
            "gate_unclear": "unclear reply" in gate_detail(gate, case["question"]),
            "gate_seconds": round(gate_seconds, 3),
            "systems": {},
        }
        for name, generator in systems.items():
            result = answer(case["question"], retriever, generator, style_chunks=style_chunks, answerable=gate)
            row["systems"][name] = {
                "status": result.status,
                "text": result.text,
                "raw_reply": result.raw_reply,
                "reason": result.reason,
                "cited_ids": result.cited_ids,
                "retrieved_ids": result.retrieved_ids,
                "latency_seconds": round(result.latency_seconds, 3),
                "term_coverage": term_coverage(case, result.text),
                # Supplementary, added after the first calibration outputs were seen (see notes).
                "raw_term_coverage": term_coverage(case, result.raw_reply or result.text),
                "repeated_tag": repeated_tag(result.raw_reply or result.text),
                "forbidden_hits": forbidden_hits(case, result.text),
                "faithful": faithful(case, result),
                "style": style_checks(result, evidence_texts),
            }
        rows.append(row)
    return rows


# --------------------------------------------------------------- aggregates


def summarize_system(rows, system):
    """Aggregate measures for one system. The denominators are part of the result.

    A "rejected" reply (withheld by the citation check) counts as an attempt in decision accuracy
    and in unsupported answered. The abstention style check always passes, because the fixed
    abstention text says "escalate". Both are written down here so a reader is not misled.
    """
    supported = [r for r in rows if not r["should_abstain"]]
    unsupported = [r for r in rows if r["should_abstain"]]
    shown = [r["systems"][system] for r in rows]
    attempted = [s for s in shown if s["status"] in ATTEMPTED]
    styled = [s for s in shown if s["style"] is not None]
    coverages = [r["systems"][system]["term_coverage"] for r in supported if r["systems"][system]["term_coverage"] is not None]
    seconds = [s["latency_seconds"] for s in shown]
    generating = [s["latency_seconds"] for s in attempted]
    return {
        "cases": len(rows),
        "statuses": dict(Counter(s["status"] for s in shown)),
        "decision_accuracy": sum((s["status"] != "abstained") == (not r["should_abstain"]) for r, s in zip(rows, shown)) / len(rows),
        "unsupported_answered": sum(r["systems"][system]["status"] != "abstained" for r in unsupported),
        "unsupported_total": len(unsupported),
        "supported_abstained": sum(r["systems"][system]["status"] == "abstained" for r in supported),
        "supported_total": len(supported),
        "term_coverage": sum(coverages) / len(coverages) if coverages else None,
        "forbidden_term_cases": sum(bool(s["forbidden_hits"]) for s in shown),
        "raw_term_coverage": (
            sum(r["systems"][system]["raw_term_coverage"] or 0 for r in supported) / len(supported) if supported else None
        ),
        "repeated_tag_replies": sum(s["repeated_tag"] for s in shown),
        "citation_check_pass": (len(attempted) - sum(s["status"] == "rejected" for s in attempted), len(attempted)),
        "faithful": (sum(r["systems"][system]["faithful"] for r in supported), len(supported)),
        "style_compliant": (sum(all(s["style"].values()) for s in styled), len(styled)),
        "withheld_replies": sum(s["status"] == "rejected" for s in shown),
        # Supplementary, added after the calibration and probe outputs were seen (see the report).
        "usable_answers": (
            sum(
                r["systems"][system]["status"] in ("answered", "simulated") and (r["systems"][system]["term_coverage"] or 0) >= 1.0
                for r in supported
            ),
            len(supported),
        ),
        "style_answered": (
            sum(all(s["style"].values()) for s in styled if s["status"] != "abstained"),
            sum(s["status"] != "abstained" for s in styled),
        ),
        "fallback_replies": sum(s["status"] == "fallback" for s in shown),
        "mean_seconds_all": statistics.mean(seconds) if seconds else 0.0,
        "mean_seconds_generating": statistics.mean(generating) if generating else 0.0,
    }


def summarize(rows, systems, retrieval_rows=None, exclude=()):
    """Aggregates per system, and the retrieval metrics (computed once, shared)."""
    unknown = sorted(set(exclude) - {r["id"] for r in rows})
    if unknown:
        raise ValueError(f"cannot exclude unknown case(s): {', '.join(unknown)}")
    kept = [r for r in rows if r["id"] not in set(exclude)]
    if not kept:
        raise ValueError("no cases are left after the exclusions")
    gate_times = [r["gate_seconds"] for r in kept if r["gate_seconds"]]
    summary = {
        "cases": len(kept),
        "excluded": sorted(set(exclude)),
        "gate_mean_seconds": statistics.mean(gate_times) if gate_times else 0.0,
        "gate_failures": sum(r.get("gate_failed", False) for r in kept),
        "gate_unclear_replies": sum(r.get("gate_unclear", False) for r in kept),
        "systems": {s: summarize_system(kept, s) for s in systems},
    }
    shared = [
        {"id": r["id"], "supported": not r["should_abstain"], "expected": r["expected_sources"], "first_rank": r["first_rank"], "best_score": r["best_score"], "top": r["top"]}
        for r in kept
    ]
    metrics = retrieval_metrics(shared)
    summary["retrieval"] = {"recall_at_k": metrics.get("recall_at_k"), "mrr": metrics.get("mrr"), "supported_cases": metrics.get("supported_cases")}
    return summary


def style_ok(shown):
    return shown["style"] is not None and all(shown["style"].values())


def differences(rows, baseline, hybrid):
    """Cases where loading the adapter changed something that can be measured."""
    changed = []
    for row in rows:
        a, b = row["systems"][baseline], row["systems"][hybrid]
        notes = []
        if a["status"] != b["status"]:
            notes.append(f"status {a['status']} -> {b['status']}")
        if a["faithful"] != b["faithful"]:
            notes.append(f"faithful {a['faithful']} -> {b['faithful']}")
        if (a["term_coverage"] or 0) != (b["term_coverage"] or 0):
            notes.append(f"terms {a['term_coverage']} -> {b['term_coverage']}")
        if style_ok(a) != style_ok(b):
            notes.append("style compliance changed")
        if not notes and a["text"] != b["text"]:
            notes.append("wording changed only")
        if notes:
            changed.append((row["id"], "; ".join(notes)))
    return changed


# -------------------------------------------------------------------- guards


def check_output_path(path, allow_overwrite):
    """A results file is evidence. Probe and final files are written once."""
    if Path(path).exists() and not allow_overwrite:
        raise FileExistsError(f"{path} already exists. Results for this run are kept; it is not run again.")


def write_results(path, text, allow_overwrite):
    """Create the results file. Without allow_overwrite the file must not exist (exclusive create)."""
    with open(path, "w" if allow_overwrite else "x", encoding="utf-8") as handle:
        handle.write(text)


def freeze_problems(tag, git):
    """Why the final test may not run yet. `git` is a callable: arguments -> (exit code, output)."""
    code, tag_commit = git(["rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}"])
    if code != 0:
        return [f"the tag {tag} does not exist. Commit the frozen code and data, then tag that commit."]
    problems = []
    code, head = git(["rev-parse", "HEAD"])
    if code != 0 or head.strip() != tag_commit.strip():
        problems.append(f"HEAD is not the commit the tag {tag} points to. Do not commit after tagging.")
    code, _ = git(["diff", "--quiet", tag, "HEAD", "--", *FROZEN_PATHS])
    if code != 0:
        problems.append(f"code or data changed between the tag {tag} and HEAD")
    code, dirty = git(["status", "--porcelain", "--", *FROZEN_PATHS])
    if code != 0:
        problems.append("git status failed, so the tree could not be checked")
    elif dirty.strip():
        problems.append("there are uncommitted changes in code or data")
    return problems


def adapter_hash(path):
    """One hash over every file in the adapter folder (names and contents). Empty if it is missing."""
    folder = Path(path) if path else None
    if folder is None or not folder.is_dir():
        return ""
    outer = hashlib.sha256()
    for file in sorted(p for p in folder.iterdir() if p.is_file()):
        outer.update(file.name.encode("utf-8"))
        outer.update(hashlib.sha256(file.read_bytes()).digest())
    return outer.hexdigest()


def fingerprint(dense_threshold=DENSE_THRESHOLD, top_k=TOP_K, gate="groq", lookup=None):
    """The setup a result depends on and git does not see: adapter, model snapshots, decoding, gate."""
    load_dotenv()
    adapter = os.getenv("ADAPTER_PATH", "")
    return {
        "adapter_path": adapter,
        "adapter_sha256": adapter_hash(adapter),
        "models": {
            role: {"repo": repo, "requested": requested or "(latest)", "cached_snapshot": cached_revision(repo, requested, lookup) or "not cached"}
            for role, repo, requested in models_in_use()
        },
        "max_new_tokens": os.getenv("MAX_NEW_TOKENS", "80"),
        "dense_threshold": dense_threshold,
        "top_k": top_k,
        "gate": gate,
        "gate_model": os.getenv("GROQ_MODEL", "") if gate == "groq" else "",
    }


def fingerprint_problems(live, record):
    """Differences between the live setup and the freeze record written before the tag."""
    if record is None:
        return ["there is no freeze record. Run --record-freeze, commit it, then tag."]
    if not record.get("adapter_sha256"):
        return ["the freeze record has no adapter hash, so the adapter cannot be checked"]
    return [f"{key} differs from the freeze record" for key in sorted(set(live) | set(record)) if live.get(key) != record.get(key)]


def run_git(arguments):
    done = subprocess.run(["git", *arguments], capture_output=True, text=True)
    return done.returncode, done.stdout


# -------------------------------------------------------------------- output


def percent(pair):
    done, total = pair
    return f"{done}/{total}" + (f" ({100 * done / total:.0f}%)" if total else "")


def print_summary(summary, title):
    print(f"\n=== {title} ({summary['cases']} cases{', excluding ' + ', '.join(summary['excluded']) if summary['excluded'] else ''}) ===")
    retrieval = summary["retrieval"]
    if retrieval["recall_at_k"] is not None:
        print(f"retrieval (shared, document level): recall@k {retrieval['recall_at_k']:.2f}, MRR {retrieval['mrr']:.2f}, {retrieval['supported_cases']} supported cases")
    names = list(summary["systems"])
    rows = [
        ("decision accuracy", lambda s: f"{s['decision_accuracy']:.2f}"),
        ("unsupported answered", lambda s: f"{s['unsupported_answered']}/{s['unsupported_total']}"),
        ("supported abstained", lambda s: f"{s['supported_abstained']}/{s['supported_total']}"),
        ("required-term coverage", lambda s: "n/a" if s["term_coverage"] is None else f"{s['term_coverage']:.2f}"),
        ("citation check passed", lambda s: percent(s["citation_check_pass"])),
        ("citation faithfulness", lambda s: percent(s["faithful"])),
        ("style compliant (shown)", lambda s: percent(s["style_compliant"])),
        ("replies withheld", lambda s: str(s["withheld_replies"])),
        ("forbidden-term cases", lambda s: str(s["forbidden_term_cases"])),
        ("mean seconds, all cases", lambda s: f"{s['mean_seconds_all']:.2f}"),
        ("mean seconds, generating", lambda s: f"{s['mean_seconds_generating']:.2f}"),
        ("statuses", lambda s: ", ".join(f"{k} {v}" for k, v in sorted(s["statuses"].items()))),
    ]
    supplementary = [
        ("usable answers", lambda s: percent(s["usable_answers"])),
        ("style, answered only", lambda s: percent(s["style_answered"])),
        ("fallback replies", lambda s: str(s["fallback_replies"])),
        ("raw-reply term coverage", lambda s: "n/a" if s["raw_term_coverage"] is None else f"{s['raw_term_coverage']:.2f}"),
        ("replies repeating a tag", lambda s: str(s["repeated_tag_replies"])),
    ]
    print(f"{'':28}" + "".join(f"{name:>46}" for name in names))
    for label, fmt in rows:
        print(f"{label:28}" + "".join(f"{fmt(summary['systems'][name]):>46}" for name in names))
    print("supplementary (not pre-registered, added after calibration and probe outputs were seen):")
    for label, fmt in supplementary:
        print(f"{label:28}" + "".join(f"{fmt(summary['systems'][name]):>46}" for name in names))
    if summary["gate_failures"] or summary["gate_unclear_replies"]:
        print(f"gate failures: {summary['gate_failures']}, unclear gate replies: {summary['gate_unclear_replies']}")
    if summary["gate_mean_seconds"]:
        print(f"shared gate, mean seconds per gated case (not in either system's latency): {summary['gate_mean_seconds']:.2f}")


def print_cases(rows, systems):
    print("\nper case:")
    for row in rows:
        truth = "unsupported" if row["should_abstain"] else "supported  "
        print(f"  {truth} {row['id']} (best score {row['best_score']:.2f}{', gate ' + row['gate'] if row['gate'] else ''})")
        for name in systems:
            s = row["systems"][name]
            flags = []
            if s["faithful"]:
                flags.append("faithful")
            if s["repeated_tag"]:
                flags.append("repeats a tag")
            if s["style"] is not None and not all(s["style"].values()):
                flags.append("style: " + ", ".join(k for k, v in s["style"].items() if not v))
            print(f"      {name}: {s['status']}{' [' + '; '.join(flags) + ']' if flags else ''}  {s['text'][:110] or s['raw_reply'][:110]!r}")


# ----------------------------------------------------------------------- CLI


@click.command()
@click.option("--cases", "cases_path", default=str(TUNING_PATH), show_default=True)
@click.option("--half", type=click.Choice(["calibration", "probe", "all"]), default="calibration", show_default=True, help="Tuning set only.")
@click.option("--final", is_flag=True, help="Run the final test. Needs the freeze tag and a clean tree. Written once.")
@click.option("--freeze-tag", default=FREEZE_TAG, show_default=True)
@click.option("--gate", type=click.Choice(["none", "groq"]), default="groq", show_default=True, help="none is the no-key path: the dense threshold alone decides.")
@click.option("--simulated", is_flag=True, help="Dry run with a stand-in generator. No model is loaded.")
@click.option("--dense-threshold", type=float, default=DENSE_THRESHOLD, show_default=True)
@click.option("--top-k", default=TOP_K, show_default=True)
@click.option("--sensitivity-exclude", "sensitivity", multiple=True, help="Also report without this case id. Repeat for several.")
@click.option("--show-cases", is_flag=True)
@click.option("--overwrite", is_flag=True, help="Calibration results or the freeze record only.")
@click.option("--no-save", is_flag=True, help="Do not write a results file (dry runs only).")
@click.option("--record-freeze", is_flag=True, help="Write reports/freeze_record.json (adapter hash, model snapshots, settings), then stop.")
def main(cases_path, half, final, freeze_tag, gate, simulated, dense_threshold, top_k, sensitivity, show_cases, overwrite, no_save, record_freeze):
    """Run baseline RAG and hybrid RAG + LoRA on the same cases and compare them."""
    if record_freeze:
        check_output_path(FREEZE_RECORD, allow_overwrite=overwrite)
        REPORTS_DIR.mkdir(exist_ok=True)
        FREEZE_RECORD.write_text(json.dumps(fingerprint(), indent=2) + "\n", encoding="utf-8")
        click.echo(f"freeze record written to {FREEZE_RECORD}. Commit it with the frozen code, then tag that commit.")
        return
    is_final = is_final_test(cases_path)
    if is_final and not final:
        raise click.UsageError("That is the final test. Run it once, with --final, after the freeze tag.")
    if final and not is_final:
        raise click.UsageError("--final is only for the final test file.")
    if final:
        if simulated:
            raise click.UsageError("The final test is never run with the stand-in generator.")
        changed = [
            name
            for name, differs in [
                ("--no-save", no_save),
                ("--overwrite", overwrite),
                ("--gate none", gate != "groq"),
                ("--dense-threshold", dense_threshold != DENSE_THRESHOLD),
                ("--top-k", top_k != TOP_K),
                ("--sensitivity-exclude", bool(sensitivity)),
            ]
            if differs
        ]
        if changed:
            raise click.UsageError("The final run uses the frozen settings only. Not allowed with --final: " + ", ".join(changed))
        sensitivity = FINAL_SENSITIVITY
        problems = freeze_problems(freeze_tag, run_git)
        try:
            record = json.loads(FREEZE_RECORD.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        problems += fingerprint_problems(fingerprint(dense_threshold, top_k, gate), record)
        if problems:
            raise click.UsageError("The freeze is not in place:\n  - " + "\n  - ".join(problems))
        label = "final"
        chosen = load_cases(cases_path)
    else:
        cases = load_cases(cases_path)
        calibration, probe = split_tuning(cases)
        chosen = {"calibration": calibration, "probe": probe, "all": cases}[half]
        if half != "calibration" and not simulated:
            if no_save:
                raise click.UsageError("The probe half is saved every time it runs. Do not use --no-save with it.")
            if half == "all":
                raise click.UsageError("--half all includes the probe half. Run calibration, or the probe half once.")
        label = f"{Path(cases_path).stem}_{half}" + ("_simulated" if simulated else "")
    output = REPORTS_DIR / f"eval_{label}.json"
    may_overwrite = overwrite and not final and half == "calibration"
    if not no_save:
        check_output_path(output, allow_overwrite=may_overwrite)
    unknown = sorted(set(sensitivity) - {case["id"] for case in chosen})
    if unknown:
        raise click.UsageError(f"unknown case id(s) in the sensitivity run: {', '.join(unknown)}")

    config = replace(RetrievalConfig.from_env(), top_k=top_k, min_score=dense_threshold)
    retriever = build_retriever(config)
    if simulated:
        systems = {"baseline (simulated)": SimulatedGenerator(), "hybrid (simulated)": SimulatedGenerator()}
    else:
        systems = {
            "baseline RAG": LocalGenerator.from_env(with_adapter=False),
            "hybrid RAG + LoRA": LocalGenerator.from_env(with_adapter=True),
        }
    answerability = None
    if gate == "groq":
        from src.answerability import LLMGate
        from src.generation import GroqGenerator

        answerability = CachedGate(LLMGate(GroqGenerator(max_tokens=256, min_interval=6.5)))

    click.echo(f"{label}: {len(chosen)} cases, dense threshold {dense_threshold}, top-k {top_k}, gate {gate}")
    rows = evaluate(chosen, retriever, systems, answerability, style_chunks=load_style_chunks())
    names = list(systems)
    summaries = {"all cases": summarize(rows, names)}
    if sensitivity:
        summaries["sensitivity"] = summarize(rows, names, exclude=sensitivity)
    for title, summary in summaries.items():
        print_summary(summary, title)
    if len(names) == 2:
        print("\nwhere loading the adapter changed something measurable:")
        for case_id, note in differences(rows, *names) or [("none", "")]:
            print(f"  {case_id}: {note}")
    if show_cases:
        print_cases(rows, names)
    if not no_save:
        REPORTS_DIR.mkdir(exist_ok=True)
        _, commit = run_git(["rev-parse", "HEAD"])
        record = {
            "label": label,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": commit.strip() or "unknown",
            "dense_threshold": dense_threshold,
            "top_k": top_k,
            "gate": gate,
            "simulated": simulated,
            "tree_dirty": bool(run_git(["status", "--porcelain"])[1].strip()),
            "fingerprint": fingerprint(dense_threshold, top_k, gate),
            "summaries": summaries,
            "cases": rows,
        }
        write_results(output, json.dumps(record, indent=2) + "\n", allow_overwrite=may_overwrite)
        click.echo(f"\nresults written to {output}")


if __name__ == "__main__":
    main()
