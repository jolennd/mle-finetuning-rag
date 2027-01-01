"""Chunk the policy documents, embed them, index them in Qdrant, and retrieve evidence.

Flow:  Markdown files -> chunks (with metadata) -> embeddings -> Qdrant index
       question -> embedding -> top-k search -> evidence threshold -> supported or not

The same retriever feeds both answer paths (baseline RAG and hybrid RAG + LoRA), so
nothing in this file knows about the language model.

Try it from the project root (the first run downloads the embedding model):
    uv run python -m src.retrieval "Can a workshop ticket be refunded 12 hours before?"
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

KNOWLEDGE_BASE_DIR = Path("data/knowledge_base")
COLLECTION = "northstar_policies"

# Decision from the tuning-set comparison (calibration half): with the style guide
# searchable, a style chunk outranked the expected policy once and MRR fell from 1.00
# to 0.93. The generation prompt still carries the style rules; they are just not searched.
DEFAULT_EXCLUDE_IDS = ("response-style",)


# ------------------------------------------------------------------ settings


@dataclass(frozen=True)
class RetrievalConfig:
    """Retrieval settings. The defaults match .env.example."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str = ""
    top_k: int = 3
    # Evidence threshold. A question whose best chunk scores below this is treated as
    # unsupported. 0.30 is only the starting hypothesis; it is chosen from the tuning set.
    min_score: float = 0.30
    # Empty means an in-memory index that is rebuilt on every run.
    vector_storage_path: str = ""

    @classmethod
    def from_env(cls):
        """Read the settings from .env (if present) and the environment."""
        load_dotenv()
        return cls(
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            embedding_revision=os.getenv("EMBEDDING_REVISION", ""),
            top_k=int(os.getenv("TOP_K", cls.top_k)),
            min_score=float(os.getenv("MIN_SCORE", cls.min_score)),
            vector_storage_path=os.getenv("VECTOR_STORAGE_PATH", ""),
        )


# -------------------------------------------------------------------- chunks


@dataclass(frozen=True)
class Chunk:
    """One passage of a policy document. The metadata travels with it everywhere."""

    doc_id: str  # the file name without ".md"; this is the ID the answer must cite
    title: str  # the document's "# " heading
    position: int  # 0-based order of the chunk inside its document
    text: str

    @property
    def chunk_id(self):
        return f"{self.doc_id}#{self.position}"

    @property
    def embedding_text(self):
        """Text that is embedded. The title gives each short chunk its topic."""
        return f"{self.title}. {self.text}"


def chunk_document(doc_id, markdown):
    """Split one Markdown document into paragraph chunks.

    The first "# " line is the title. Every following blank-line-separated paragraph
    becomes one chunk, with its line breaks turned into single spaces.
    """
    lines = markdown.strip().splitlines()
    title = doc_id
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        lines = lines[1:]
    paragraphs = re.split(r"\n\s*\n", "\n".join(lines).strip())
    chunks = []
    for paragraph in paragraphs:
        text = re.sub(r"\s+", " ", paragraph).strip()
        if text:
            chunks.append(Chunk(doc_id=doc_id, title=title, position=len(chunks), text=text))
    return chunks


def load_chunks(directory=KNOWLEDGE_BASE_DIR, exclude_ids=()):
    """Chunk every Markdown file in the directory.

    exclude_ids lists documents to leave out of the index, for example "response-style"
    if you decide a style guide should not compete with policy text during search.
    """
    chunks = []
    for path in sorted(Path(directory).glob("*.md")):
        if path.stem in exclude_ids:
            continue
        chunks.extend(chunk_document(path.stem, path.read_text(encoding="utf-8")))
    return chunks


# ----------------------------------------------------------------- embedding


class SentenceEmbedder:
    """Wraps a Sentence Transformers model. Embeddings are unit length, so the dot
    product between two of them is their cosine similarity."""

    def __init__(self, model_name, revision=""):
        from sentence_transformers import SentenceTransformer  # slow import, so load late

        self.model = SentenceTransformer(model_name, revision=revision or None)

    def __call__(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True))


# ----------------------------------------------------------------- retrieval


@dataclass(frozen=True)
class Evidence:
    """A retrieved chunk plus its similarity score."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    top_k: list  # the best chunks in score order, passing or not (for retrieval metrics)
    min_score: float

    @property
    def best_score(self):
        return self.top_k[0].score if self.top_k else 0.0

    @property
    def evidence(self):
        """Only the chunks at or above the threshold. The answer paths use these."""
        return [item for item in self.top_k if item.score >= self.min_score]

    @property
    def supported(self):
        """False means abstain: nothing retrieved is strong enough to answer from."""
        return bool(self.evidence)


class Retriever:
    """Builds a Qdrant index from chunks and answers questions with evidence."""

    def __init__(self, chunks, embed, config=RetrievalConfig()):
        self.config = config
        self.embed = embed
        self.chunks = list(chunks)
        path = config.vector_storage_path
        self.client = QdrantClient(path=path) if path else QdrantClient(":memory:")
        self._build_index()

    def _build_index(self):
        vectors = self.embed([chunk.embedding_text for chunk in self.chunks])
        # Every command rebuilds the index, so start from a clean collection.
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=int(vectors.shape[1]), distance=Distance.COSINE),
        )
        points = [
            PointStruct(
                id=index,
                vector=vector.tolist(),
                payload={
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "position": chunk.position,
                    "text": chunk.text,
                },
            )
            for index, (chunk, vector) in enumerate(zip(self.chunks, vectors))
        ]
        self.client.upsert(COLLECTION, points=points)

    def retrieve(self, question):
        """Return the top-k chunks for a question, with scores and the threshold decision."""
        vector = self.embed([question])[0].tolist()
        hits = self.client.query_points(
            COLLECTION, query=vector, limit=self.config.top_k, with_payload=True
        ).points
        top_k = [
            Evidence(
                chunk=Chunk(
                    doc_id=hit.payload["doc_id"],
                    title=hit.payload["title"],
                    position=hit.payload["position"],
                    text=hit.payload["text"],
                ),
                score=float(hit.score),
            )
            for hit in hits
        ]
        return RetrievalResult(question=question, top_k=top_k, min_score=self.config.min_score)


def build_retriever(config=None, exclude_ids=DEFAULT_EXCLUDE_IDS):
    """Convenience: chunk the knowledge base, load the real embedding model, build the index."""
    config = config or RetrievalConfig.from_env()
    embed = SentenceEmbedder(config.embedding_model, config.embedding_revision)
    return Retriever(load_chunks(exclude_ids=exclude_ids), embed, config)


# ----------------------------------------------------------------------- CLI


@click.command()
@click.argument("question")
def main(question):
    """Show the retrieved evidence and the supported/abstain decision for QUESTION."""
    retriever = build_retriever()
    result = retriever.retrieve(question)
    print(f"question: {question}")
    print(f"threshold: {result.min_score}   best score: {result.best_score:.3f}")
    for item in result.top_k:
        mark = "pass" if item.score >= result.min_score else "below"
        print(f"  {item.score:.3f} [{mark}] [{item.chunk.doc_id}#{item.chunk.position}] {item.chunk.text[:90]}")
    print("decision:", "supported" if result.supported else "abstain (no evidence passes the threshold)")


if __name__ == "__main__":
    main()
