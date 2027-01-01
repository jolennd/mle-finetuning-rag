"""Tests for src/revisions.py. A fake lookup stands in for the Hugging Face cache."""

from src import revisions


def test_the_snapshot_folder_name_is_the_commit_hash():
    lookup = lambda repo_id, revision=None, local_files_only=True: "/cache/models--x/snapshots/abc123"
    assert revisions.cached_revision("x/y", lookup=lookup) == "abc123"


def test_a_model_that_is_not_cached_gives_an_empty_revision():
    def missing(repo_id, revision=None, local_files_only=True):
        raise FileNotFoundError(repo_id)

    assert revisions.cached_revision("x/y", lookup=missing) == ""


def test_report_marks_requested_and_missing_revisions():
    lookup = lambda repo_id, revision=None, local_files_only=True: f"/c/snapshots/{revision or 'main-hash'}"
    rows = revisions.report([("base", "a/b", ""), ("other", "c/d", "v1")], lookup=lookup)
    assert rows == [("base", "a/b", "(latest)", "main-hash"), ("other", "c/d", "v1", "v1")]
