"""Second check: a cross-encoder that reads the question and a chunk together.

The dense retriever scores how close a question is to a chunk in meaning. A near-miss
question ("how long is the recovery link valid?") is close to the recovery policy even
though the policy never answers it, so the dense score alone cannot reject it. A
cross-encoder reads the pair and scores whether the chunk is a good match for the
question, which is closer to "does it answer this?".

Cross-encoder scores are not on the same scale as the dense scores, so they get their
own threshold. Choose it on the calibration half, as with the dense threshold.
"""

from src.retrieval import Evidence, RetrievalResult

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderScorer:
    """Wraps a Sentence Transformers CrossEncoder. Call it with (question, passages)."""

    def __init__(self, model_name=CROSS_ENCODER_MODEL):
        from sentence_transformers import CrossEncoder  # slow import, so load late

        self.model = CrossEncoder(model_name)

    def __call__(self, question, passages):
        pairs = [(question, passage) for passage in passages]
        return [float(score) for score in self.model.predict(pairs)]


def rerank(result, scorer, min_score):
    """Re-score the chunks of a retrieval result and return them best first.

    min_score is the cross-encoder threshold, not the dense one.
    """
    scores = scorer(result.question, [item.chunk.text for item in result.top_k])
    reranked = sorted(
        (Evidence(chunk=item.chunk, score=score) for item, score in zip(result.top_k, scores)),
        key=lambda item: item.score,
        reverse=True,
    )
    return RetrievalResult(question=result.question, top_k=reranked, min_score=min_score)


def rerank_cases(retriever, scorer, cases):
    """Rows in the same shape as retrieval_analysis.score_cases, using cross-encoder scores."""
    rows = []
    for case in cases:
        result = rerank(retriever.retrieve(case["question"]), scorer, min_score=0.0)
        expected = set(case["expected_sources"])
        first_rank = next(
            (rank for rank, item in enumerate(result.top_k, start=1) if item.chunk.doc_id in expected), None
        )
        rows.append(
            {
                "id": case["id"],
                "supported": not case["should_abstain"],
                "expected": sorted(expected),
                "first_rank": first_rank,
                "best_score": result.best_score,
                "top": [(i.chunk.doc_id, i.chunk.position, i.score) for i in result.top_k],
            }
        )
    return rows
