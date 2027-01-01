"""Compare retrieval settings on the TUNING cases. Never run this on the final test.

It answers three questions:
  1. Does retrieval find the expected policy? (recall@k and mean reciprocal rank)
  2. Where do the best scores of supported and unsupported questions sit, and does any
     single threshold separate them?
  3. Does the style guide ("response-style") help or hurt when it is searchable?

The tuning set is split into a calibration half and a probe half. Choose a threshold
from the calibration half, then check it once on the probe half.

Run from the project root (the first run downloads the embedding model):
    uv run python -m src.retrieval_analysis
"""

from dataclasses import replace

import click

from src.data_validation import TUNING_PATH, is_final_test, load_cases
from src.retrieval import RetrievalConfig, Retriever, SentenceEmbedder, load_chunks

STYLE_DOC = "response-style"
THRESHOLDS = [round(0.10 + 0.05 * step, 2) for step in range(14)]  # 0.10 to 0.75


# ------------------------------------------------------------------- split


def split_tuning(cases):
    """Split into (calibration, probe). Supported and unsupported cases are split
    separately, alternating in file order, so both halves keep the same mix."""
    calibration, probe = [], []
    for group in ([c for c in cases if not c["should_abstain"]], [c for c in cases if c["should_abstain"]]):
        calibration += group[0::2]
        probe += group[1::2]
    return calibration, probe


# ----------------------------------------------------------------- scoring


def score_cases(retriever, cases):
    """Retrieve for every case and keep what the analysis needs."""
    rows = []
    for case in cases:
        result = retriever.retrieve(case["question"])
        expected = set(case["expected_sources"])
        first_rank = next(
            (rank for rank, item in enumerate(result.top_k, start=1) if item.chunk.doc_id in expected), None
        )
        rows.append(
            {
                "id": case["id"],
                "supported": not case["should_abstain"],
                "expected": sorted(expected),
                "first_rank": first_rank,  # rank of the first expected chunk, None if missed
                "best_score": result.best_score,
                "top": [(i.chunk.doc_id, i.chunk.position, i.score) for i in result.top_k],
            }
        )
    return rows


# ----------------------------------------------------------------- metrics


def retrieval_metrics(rows):
    """Recall@k and MRR over the supported cases only (unsupported cases have no target)."""
    supported = [r for r in rows if r["supported"]]
    if not supported:
        return {}
    found = [r for r in supported if r["first_rank"] is not None]
    style_in_top = [r for r in rows if any(doc == STYLE_DOC for doc, _, _ in r["top"])]
    style_above = [
        r
        for r in supported
        if r["first_rank"] is None or any(doc == STYLE_DOC for doc, _, _ in r["top"][: r["first_rank"] - 1])
    ]
    unsupported_style_best = [r for r in rows if not r["supported"] and r["top"] and r["top"][0][0] == STYLE_DOC]
    return {
        "supported_cases": len(supported),
        "recall_at_k": len(found) / len(supported),
        "mrr": sum(1 / r["first_rank"] for r in found) / len(supported),
        "cases_with_style_chunk_in_top_k": len(style_in_top),
        "supported_where_style_chunk_ranks_above_expected_or_expected_missed": len(style_above),
        "unsupported_whose_best_chunk_is_style": len(unsupported_style_best),
    }


def candidate_thresholds(rows):
    """Thresholds that sit between neighbouring scores. Use these for scores that are
    not on a 0 to 1 scale, such as cross-encoder scores."""
    scores = sorted({round(r["best_score"], 4) for r in rows})
    if not scores:
        return []
    middles = [round((a + b) / 2, 4) for a, b in zip(scores, scores[1:])]
    return [round(scores[0] - 0.01, 4)] + middles + [round(scores[-1] + 0.01, 4)]


def threshold_sweep(rows, thresholds=THRESHOLDS):
    """For each threshold: supported cases kept, and unsupported cases wrongly kept."""
    supported = [r for r in rows if r["supported"]]
    unsupported = [r for r in rows if not r["supported"]]
    table = []
    for t in thresholds:
        kept = sum(r["best_score"] >= t for r in supported)
        wrongly_kept = sum(r["best_score"] >= t for r in unsupported)
        correct = kept + (len(unsupported) - wrongly_kept)
        table.append(
            {
                "threshold": t,
                "supported_kept": kept,
                "supported_total": len(supported),
                "unsupported_wrongly_kept": wrongly_kept,
                "unsupported_total": len(unsupported),
                "decision_accuracy": correct / len(rows) if rows else 0.0,
            }
        )
    return table


def separation_summary(rows):
    """Is there a gap between the best supported and unsupported scores?

    If the lowest supported best-score is above the highest unsupported best-score, one
    threshold inside that gap separates them. If not, the scores overlap, and a second
    check is needed.
    """
    supported = sorted((r["best_score"], r["id"]) for r in rows if r["supported"])
    unsupported = sorted((r["best_score"], r["id"]) for r in rows if not r["supported"])
    if not supported or not unsupported:
        return None  # nothing to compare when one group is empty
    lowest_supported, highest_unsupported = supported[0], unsupported[-1]
    return {
        "lowest_supported": lowest_supported,
        "highest_unsupported": highest_unsupported,
        "separable": lowest_supported[0] > highest_unsupported[0],
        "unsupported_above_lowest_supported": [i for s, i in unsupported if s >= lowest_supported[0]],
    }


# ------------------------------------------------------------------ output


def print_report(label, rows, show_cases, thresholds=None):
    print(f"\n=== {label} ({len(rows)} cases) ===")
    metrics = retrieval_metrics(rows)
    for name, value in metrics.items():
        print(f"  {name}: {value:.2f}" if isinstance(value, float) else f"  {name}: {value}")
    print("  (a hit means the right policy document, not the exact chunk)")
    separation = separation_summary(rows)
    if separation is None:
        print("  this group has no supported or no unsupported cases, so scores cannot be compared")
    else:
        print(f"  lowest supported best score:   {separation['lowest_supported'][0]:.3f} ({separation['lowest_supported'][1]})")
        print(f"  highest unsupported best score: {separation['highest_unsupported'][0]:.3f} ({separation['highest_unsupported'][1]})")
        print(f"  one threshold separates them: {'yes' if separation['separable'] else 'NO, the scores overlap'}")
        if not separation["separable"]:
            print(f"  unsupported cases scoring above the lowest supported case: {', '.join(separation['unsupported_above_lowest_supported'])}")
    print("  threshold | supported kept | unsupported wrongly kept | decision accuracy")
    for line in threshold_sweep(rows, thresholds or THRESHOLDS):
        print(
            f"   {line['threshold']:.3f}    | {line['supported_kept']:>2}/{line['supported_total']:<2}"
            f"          | {line['unsupported_wrongly_kept']:>2}/{line['unsupported_total']:<2}"
            f"                     | {line['decision_accuracy']:.2f}"
        )
    if show_cases:
        print("  per case (best first; * marks an expected source):")
        for r in rows:
            kind = "supported  " if r["supported"] else "unsupported"
            shown = " ".join(
                f"{doc}#{pos}:{score:.2f}{'*' if doc in r['expected'] else ''}" for doc, pos, score in r["top"]
            )
            print(f"   {kind} {r['id']}: {shown}")


@click.command()
@click.option("--cases", "cases_path", default=str(TUNING_PATH), help="Tuning cases file.")
@click.option("--top-k", default=3, show_default=True)
@click.option("--show-cases", is_flag=True, help="Also print the retrieved chunks for every case.")
@click.option("--rerank", is_flag=True, help="Also score the retrieved chunks with the cross-encoder.")
@click.option("--candidates", default=5, show_default=True, help="Chunks passed to the cross-encoder.")
@click.option(
    "--half",
    type=click.Choice(["calibration", "probe"]),
    default="calibration",
    show_default=True,
    help="Choose the threshold on the calibration half. Use the probe half once, to check it.",
)
def main(cases_path, top_k, show_cases, rerank, candidates, half):
    """Compare retrieval with and without the style guide, on the tuning set."""
    if is_final_test(cases_path):
        raise click.UsageError("Never run this analysis on the final test. Use the tuning cases.")
    cases = load_cases(cases_path)
    calibration, probe = split_tuning(cases)
    config = replace(RetrievalConfig.from_env(), top_k=top_k)
    embed = SentenceEmbedder(config.embedding_model, config.embedding_revision)
    chosen = calibration if half == "calibration" else probe
    variants = {
        "style guide searchable": Retriever(load_chunks(), embed, config),
        "style guide left out": Retriever(load_chunks(exclude_ids=(STYLE_DOC,)), embed, config),
    }
    if rerank:
        # The style guide stays out, as decided. Compare dense scores with cross-encoder scores.
        from src.reranking import CrossEncoderScorer, rerank_cases

        retriever = Retriever(load_chunks(exclude_ids=(STYLE_DOC,)), embed, replace(config, top_k=candidates))
        dense_rows = score_cases(retriever, chosen)
        cross_rows = rerank_cases(retriever, CrossEncoderScorer(), chosen)
        print_report(f"dense scores, style guide left out, top {candidates}, {half} half", dense_rows, show_cases)
        print_report(
            f"cross-encoder scores over the top {candidates}, {half} half",
            cross_rows,
            show_cases,
            thresholds=candidate_thresholds(cross_rows),
        )
        return
    for name, retriever in variants.items():
        print_report(f"{name}, {half} half", score_cases(retriever, chosen), show_cases)


if __name__ == "__main__":
    main()
