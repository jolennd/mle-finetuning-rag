"""Show the exact model snapshots in the local cache, for the evaluation report.

    uv run python -m src.revisions

Models downloaded without a pinned revision follow the latest upstream weights. The commit
hash printed here says which version this machine actually used, so a result can be tied to it.
Nothing is downloaded: a model that is not cached yet shows as not cached.
"""

import os
from pathlib import Path

import click
from dotenv import load_dotenv

from src.answerability import QA_MODEL
from src.reranking import CROSS_ENCODER_MODEL


def cached_revision(repo_id, revision="", lookup=None):
    """Commit hash of the cached snapshot, or "" when the model is not cached."""
    if lookup is None:
        from huggingface_hub import snapshot_download as lookup
    try:
        return Path(lookup(repo_id, revision=revision or None, local_files_only=True)).name
    except Exception:  # not cached, or the cache layout is unusual
        return ""


def models_in_use():
    """(role, repo id, requested revision) for every model the project can load."""
    load_dotenv()
    return [
        ("base model", os.getenv("BASE_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct"), os.getenv("BASE_MODEL_REVISION", "")),
        ("embedding model", os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"), os.getenv("EMBEDDING_REVISION", "")),
        ("local QA gate", QA_MODEL, ""),
        ("cross-encoder (negative result)", CROSS_ENCODER_MODEL, ""),
    ]


def report(models, lookup=None):
    return [
        (role, repo_id, requested or "(latest)", cached_revision(repo_id, requested, lookup) or "not cached")
        for role, repo_id, requested in models
    ]


@click.command()
def main():
    """Print the cached commit hash of each model."""
    for role, repo_id, requested, found in report(models_in_use()):
        click.echo(f"{role}: {repo_id}\n    requested {requested}, cached snapshot {found}")


if __name__ == "__main__":
    main()
