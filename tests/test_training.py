"""Tests for src/training.py. No model and no torch: a character-level fake tokenizer stands in.

The real optimization loop needs the model and runs on your machine:
    uv run python -m src.training train --dry-run
    uv run python -m src.training train
"""

import json

import pytest

from src import training
from src.data_validation import load_training
from src.generation import format_prompt

EXAMPLE = {
    "id": "train-x",
    "context": "[refunds] Standard purchases are refundable within 30 calendar days.",
    "question": "Can I get a refund?",
    "answer": "Yes. [refunds]",
}


class FakeTokenizer:
    """Chat template as plain tags; one token per character, so prefixes behave."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages if m["role"] == "user")
        if add_generation_prompt:
            return text + "<assistant>"
        assistant = [m for m in messages if m["role"] == "assistant"]
        return text + (f"<assistant>{assistant[0]['content']}</assistant>" if assistant else "")

    def __call__(self, text):
        return {"input_ids": [ord(c) for c in text]}


# ------------------------------------------------------------ serialization


def test_prompt_uses_the_same_layout_as_answering():
    prompt_text, full_text = training.serialize(EXAMPLE, FakeTokenizer())
    assert format_prompt(EXAMPLE["context"], EXAMPLE["question"]) in prompt_text
    assert prompt_text.endswith("<assistant>")
    assert full_text.startswith(prompt_text) and "Yes. [refunds]" in full_text


def test_only_answer_tokens_count_toward_the_loss():
    feature = training.build_features(EXAMPLE, FakeTokenizer(), max_length=1000)
    n = feature["prompt_tokens"]
    assert all(label == -100 for label in feature["labels"][:n])
    assert feature["labels"][n:] == feature["input_ids"][n:] and len(feature["labels"]) == len(feature["input_ids"])


def test_too_long_examples_raise_instead_of_being_cut():
    with pytest.raises(ValueError, match="train-x.*do not truncate"):
        training.build_features(EXAMPLE, FakeTokenizer(), max_length=20)


def test_a_prompt_that_is_not_a_token_prefix_is_rejected():
    class Odd(FakeTokenizer):
        def __call__(self, text):
            ids = super().__call__(text)["input_ids"]
            return {"input_ids": ids[::-1] if text.endswith("<assistant>") else ids}

    with pytest.raises(ValueError, match="not a prefix"):
        training.build_features(EXAMPLE, Odd(), max_length=1000)


def test_every_supplied_training_example_serializes():
    examples = load_training()
    training.check_training_data(examples)
    for example in examples:
        training.build_features(example, FakeTokenizer(), max_length=5000)


# -------------------------------------------------------------- batching


def test_collate_pads_on_the_right_and_masks_the_padding():
    batch = training.collate(
        [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [4], "labels": [4]},
        ],
        pad_id=0,
    )
    assert batch["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"] == [[-100, 2, 3], [4, -100, -100]]


def test_batch_order_is_repeatable_and_covers_every_example_each_epoch():
    first = training.batch_order(10, 4, epochs=3, seed=42)
    assert first == training.batch_order(10, 4, epochs=3, seed=42)
    assert first != training.batch_order(10, 4, epochs=3, seed=7)
    for epoch in first:
        assert sorted(i for batch in epoch for i in batch) == list(range(10))
        assert [len(batch) for batch in epoch] == [4, 4, 2]


def test_epoch_means_average_the_steps_of_each_epoch():
    history = [{"epoch": 1, "loss": 2.0}, {"epoch": 1, "loss": 4.0}, {"epoch": 2, "loss": 1.0}]
    assert training.epoch_means(history) == [3.0, 1.0]


# ------------------------------------------------------------ data choices


def test_excluding_examples_is_explicit():
    examples = [{"id": "a"}, {"id": "b"}]
    assert training.select_examples(examples, ["a"]) == [{"id": "b"}]
    with pytest.raises(ValueError, match="unknown"):
        training.select_examples(examples, ["missing"])


def test_a_saved_adapter_is_not_overwritten_by_accident(tmp_path):
    training.check_adapter_dir(tmp_path / "new", overwrite=False)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "adapter_model.safetensors").write_text("x")
    with pytest.raises(FileExistsError):
        training.check_adapter_dir(tmp_path / "old", overwrite=False)
    training.check_adapter_dir(tmp_path / "old", overwrite=True)


# ----------------------------------------------------------- run record


def test_config_reads_the_environment(monkeypatch):
    monkeypatch.setattr(training, "load_dotenv", lambda: None)
    monkeypatch.setenv("TRAIN_EPOCHS", "3")
    monkeypatch.setenv("LEARNING_RATE", "0.001")
    monkeypatch.setenv("RANDOM_SEED", "7")
    monkeypatch.setenv("MAX_SEQUENCE_LENGTH", "300")
    config = training.TrainingConfig.from_env()
    assert (config.epochs, config.learning_rate, config.seed, config.max_sequence_length) == (3, 0.001, 7, 300)


def test_run_record_holds_everything_the_course_asks_for():
    config = training.TrainingConfig()
    history = [{"epoch": 1, "step": 1, "loss": 3.0}, {"epoch": 2, "step": 2, "loss": 1.0}]
    record = training.run_record(
        config, ["train-1"], ["train-2"], history, 1000, 100000, "abc123", "2026-12-29T00:00:00+00:00", 12.34, {"torch": "x"}
    )
    json.dumps(record)  # must be writable as JSON
    assert record["base_model"] and record["base_model_revision_loaded"] == "abc123"
    assert record["prompt_serialization"]
    assert set(record["lora"]) == {"target_modules", "rank", "alpha", "dropout"}
    assert {"sequence_length", "epochs", "learning_rate", "random_seed"} <= set(record["training"])
    assert record["parameters"] == {"trainable": 1000, "total": 100000, "trainable_percent": 1.0}
    assert record["adapter_path"] == config.adapter_path
    assert record["data"]["examples_excluded"] == ["train-2"] and len(record["data"]["sha256"]) == 64
    assert record["loss"]["first_step"] == 3.0 and record["loss"]["last_step"] == 1.0


def test_excluding_every_example_is_an_error():
    examples = load_training()[:2]
    with pytest.raises(ValueError, match="no training examples"):
        training.select_examples(examples, [example["id"] for example in examples])


def test_the_run_record_copy_in_reports_is_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "REPORTS_DIR", tmp_path)
    training.check_record_path("artifacts/a", overwrite=False)
    (tmp_path / "training_run_a.json").write_text("{}")
    with pytest.raises(FileExistsError):
        training.check_record_path("artifacts/a", overwrite=False)
    training.check_record_path("artifacts/a", overwrite=True)

