"""Train the LoRA adapter on the supplied training examples.

    uv run python -m src.data_validation                 # first: the data layers must be valid
    uv run python -m src.training train --dry-run        # check serialization and lengths only
    uv run python -m src.training train                  # real optimization loop, saves the adapter
    uv run python -m src.training reload                 # load the saved adapter and answer once

What this file does, in order:
  1. Reads the training examples and refuses to start if they have problems.
  2. Serializes every example with the same prompt and chat template that answering uses
     (generation.format_prompt, then the model's chat template). The loss counts only the
     answer tokens, never the prompt tokens.
  3. Wraps the base model with LoRA (PEFT) and runs a plain PyTorch loop with AdamW.
  4. Saves only the adapter (the base model files are not copied) and a run record with every
     setting the course asks for, the parameter counts and the loss history.

This file never reads the final test, the tuning cases or the Groq key. Training loss going
down is not evidence that the adapter helps. That is judged on held-out cases.
"""

import hashlib
import json
import os
import platform
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import click
from dotenv import load_dotenv

from src.data_validation import TRAINING_PATH, load_knowledge_base, load_training, validate_training
from src.generation import INSTRUCTION, LocalGenerator, format_prompt
from src.revisions import cached_revision

DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
GRAD_CLIP = 1.0
REPORTS_DIR = Path("reports")
RUN_RECORD = "training_run.json"


@dataclass(frozen=True)
class TrainingConfig:
    base_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    revision: str = ""
    adapter_path: str = "artifacts/support-lora-adapter"
    max_sequence_length: int = 256
    epochs: int = 8
    learning_rate: float = 0.0002
    seed: int = 42
    batch_size: int = 4
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple = DEFAULT_TARGET_MODULES
    device: str = "cpu"

    @classmethod
    def from_env(cls):
        load_dotenv()
        defaults = cls()
        return cls(
            base_model=os.getenv("BASE_MODEL", defaults.base_model),
            revision=os.getenv("BASE_MODEL_REVISION", ""),
            adapter_path=os.getenv("ADAPTER_PATH", defaults.adapter_path),
            max_sequence_length=int(os.getenv("MAX_SEQUENCE_LENGTH", defaults.max_sequence_length)),
            epochs=int(os.getenv("TRAIN_EPOCHS", defaults.epochs)),
            learning_rate=float(os.getenv("LEARNING_RATE", defaults.learning_rate)),
            seed=int(os.getenv("RANDOM_SEED", defaults.seed)),
        )


# ------------------------------------------------------------ data selection


def select_examples(examples, excluded=()):
    """Drop the named examples. Leaving one out is a labelled choice, so an unknown id is an error."""
    known = {example["id"] for example in examples}
    unknown = sorted(set(excluded) - known)
    if unknown:
        raise ValueError(f"cannot exclude unknown training example(s): {', '.join(unknown)}")
    kept = [example for example in examples if example["id"] not in set(excluded)]
    if not kept:
        raise ValueError("no training examples are left after the exclusions")
    return kept


def check_training_data(examples):
    """Training-only checks. This does not open the final test."""
    problems = validate_training(examples, set(load_knowledge_base()))
    if problems:
        raise ValueError("the training data has problems:\n  - " + "\n  - ".join(problems))


# ------------------------------------------------------------- serialization


def serialize(example, tokenizer):
    """Return (prompt_text, full_text).

    The prompt is exactly what LocalGenerator builds at answer time: format_prompt, wrapped in
    the model's chat template with the assistant turn opened. The full text adds the reference
    answer and the end-of-turn marker.
    """
    messages = [{"role": "user", "content": format_prompt(example["context"], example["question"])}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": example["answer"]}], tokenize=False
    )
    if not full_text.startswith(prompt_text):
        raise ValueError(f"{example['id']}: the chat template does not extend the answering prompt")
    return prompt_text, full_text


def build_features(example, tokenizer, max_length):
    """Token ids plus labels. Prompt tokens get -100, so the loss counts only the answer.

    Too-long examples raise an error. Cutting them would remove the end of the answer.
    """
    prompt_text, full_text = serialize(example, tokenizer)
    prompt_ids = list(tokenizer(prompt_text)["input_ids"])
    full_ids = list(tokenizer(full_text)["input_ids"])
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"{example['id']}: the prompt tokens are not a prefix of the full tokens")
    if len(full_ids) > max_length:
        raise ValueError(
            f"{example['id']}: {len(full_ids)} tokens is longer than MAX_SEQUENCE_LENGTH {max_length}. "
            "Raise the limit; do not truncate."
        )
    return {
        "id": example["id"],
        "input_ids": full_ids,
        "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):],
        "prompt_tokens": len(prompt_ids),
    }


def collate(features, pad_id):
    """Pad a batch on the right. Padding is masked out of attention and out of the loss."""
    longest = max(len(f["input_ids"]) for f in features)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        pad = longest - len(f["input_ids"])
        batch["input_ids"].append(f["input_ids"] + [pad_id] * pad)
        batch["attention_mask"].append([1] * len(f["input_ids"]) + [0] * pad)
        batch["labels"].append(f["labels"] + [-100] * pad)
    return batch


def batch_order(count, batch_size, epochs, seed):
    """For each epoch, the example indices in batches. Shuffled per epoch with the seed."""
    rng = random.Random(seed)
    schedule = []
    for _ in range(epochs):
        order = list(range(count))
        rng.shuffle(order)
        schedule.append([order[i : i + batch_size] for i in range(0, count, batch_size)])
    return schedule


def epoch_means(history):
    """Mean loss per epoch from the per-step history."""
    by_epoch = {}
    for step in history:
        by_epoch.setdefault(step["epoch"], []).append(step["loss"])
    return [round(sum(losses) / len(losses), 4) for _, losses in sorted(by_epoch.items())]


# ------------------------------------------------------------------ run record


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_record(config, used_ids, excluded, history, trainable, total, loaded_revision, started, seconds, versions):
    """Everything the evaluation report needs about this training run."""
    return {
        "base_model": config.base_model,
        "base_model_revision_requested": config.revision or "(latest upstream)",
        "base_model_revision_loaded": loaded_revision or "(not reported by the library)",
        "prompt_serialization": (
            "generation.format_prompt(context, question), wrapped in the base model's chat template "
            "(one user turn, assistant turn opened). The loss counts the answer tokens only."
        ),
        "instruction": INSTRUCTION,
        "lora": {
            "target_modules": list(config.target_modules),
            "rank": config.rank,
            "alpha": config.alpha,
            "dropout": config.dropout,
        },
        "training": {
            "sequence_length": config.max_sequence_length,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "random_seed": config.seed,
            "batch_size": config.batch_size,
            "optimizer": "AdamW",
            "gradient_clip_norm": GRAD_CLIP,
            "device": config.device,
        },
        "parameters": {
            "trainable": trainable,
            "total": total,
            "trainable_percent": round(100 * trainable / total, 4) if total else 0.0,
        },
        "data": {
            "file": str(TRAINING_PATH),
            "sha256": sha256_of(TRAINING_PATH),
            "examples_used": list(used_ids),
            "examples_excluded": list(excluded),
        },
        "loss": {
            "first_step": history[0]["loss"] if history else None,
            "last_step": history[-1]["loss"] if history else None,
            "mean_by_epoch": epoch_means(history),
            "history": history,
        },
        "adapter_path": config.adapter_path,
        "versions": versions,
        "started_utc": started,
        "seconds": round(seconds, 1),
        "note": (
            "Training loss alone does not show that the adapter helps. "
            "Judge the adapter on held-out cases, against the baseline."
        ),
    }


def check_adapter_dir(path, overwrite):
    """Never overwrite a saved adapter by accident."""
    directory = Path(path)
    if directory.exists() and any(directory.iterdir()) and not overwrite:
        raise FileExistsError(f"{path} already holds files. Use --overwrite, or choose another --adapter-path.")


def check_record_path(adapter_path, overwrite):
    """The copy of the run record in reports/ is evidence too. Never overwrite it by accident."""
    copy = REPORTS_DIR / f"training_run_{Path(adapter_path).name}.json"
    if copy.exists() and not overwrite:
        raise FileExistsError(f"{copy} already exists. Use --overwrite, or choose another --adapter-path.")


# ------------------------------------------------------------------- training


def train(config, examples, excluded=(), log=print):
    """The real optimization loop. Needs torch, transformers and peft."""
    import numpy
    import peft
    import torch
    import transformers
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clock = time.perf_counter()
    random.seed(config.seed)
    numpy.random.seed(config.seed)
    torch.manual_seed(config.seed)

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, revision=config.revision or None)
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model, revision=config.revision or None, dtype=torch.float32
    )
    loaded_revision = getattr(model.config, "_commit_hash", "") or cached_revision(config.base_model, config.revision)
    features = [build_features(example, tokenizer, config.max_sequence_length) for example in examples]

    torch.manual_seed(config.seed)  # the LoRA starting weights depend on this
    model = get_peft_model(
        model,
        LoraConfig(
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=config.dropout,
            target_modules=list(config.target_modules),
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        ),
    )
    model.to(config.device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.3f}%)")

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model.train()
    history = []
    for epoch, batches in enumerate(batch_order(len(features), config.batch_size, config.epochs, config.seed), 1):
        for indices in batches:
            batch = collate([features[i] for i in indices], pad_id)
            tensors = {name: torch.tensor(values, device=config.device) for name, values in batch.items()}
            loss = model(**tensors).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad()
            history.append({"epoch": epoch, "step": len(history) + 1, "loss": round(loss.item(), 4)})
        log(f"epoch {epoch}/{config.epochs}: mean loss {epoch_means(history)[-1]}")
    model.eval()

    Path(config.adapter_path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config.adapter_path)  # adapter files only; the base model is not copied
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    }
    record = run_record(
        config,
        [example["id"] for example in examples],
        list(excluded),
        history,
        trainable,
        total,
        loaded_revision,
        started,
        time.perf_counter() - clock,
        versions,
    )
    return record


def save_record(record, adapter_path):
    """Write the run record next to the adapter (ignored by git) and a copy in reports/."""
    text = json.dumps(record, indent=2) + "\n"
    (Path(adapter_path) / RUN_RECORD).write_text(text, encoding="utf-8")
    REPORTS_DIR.mkdir(exist_ok=True)
    copy = REPORTS_DIR / f"training_run_{Path(adapter_path).name}.json"
    copy.write_text(text, encoding="utf-8")
    return copy


# ------------------------------------------------------------------------ CLI


@click.group()
def cli():
    """Train the LoRA adapter, or reload it to check that it loads."""


@cli.command("train")
@click.option("--adapter-path", default=None, help="Where to save the adapter. Defaults to ADAPTER_PATH.")
@click.option("--exclude", "excluded", multiple=True, help="Training example id to leave out. Repeat for several. A labelled variant run.")
@click.option("--epochs", type=int, default=None, help="Defaults to TRAIN_EPOCHS.")
@click.option("--batch-size", type=int, default=None)
@click.option("--rank", type=int, default=None)
@click.option("--alpha", type=int, default=None)
@click.option("--dropout", type=float, default=None)
@click.option("--device", default=None, help="cpu (default, most repeatable), mps or cuda.")
@click.option("--dry-run", is_flag=True, help="Check serialization and token lengths without training.")
@click.option("--overwrite", is_flag=True, help="Allow writing into a folder that already holds an adapter.")
def train_command(adapter_path, excluded, epochs, batch_size, rank, alpha, dropout, device, dry_run, overwrite):
    """Run the real optimization loop and save the adapter and its run record."""
    config = TrainingConfig.from_env()
    overrides = {
        "adapter_path": adapter_path,
        "epochs": epochs,
        "batch_size": batch_size,
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "device": device,
    }
    config = TrainingConfig(**{**asdict(config), **{k: v for k, v in overrides.items() if v is not None}})

    all_examples = load_training()
    check_training_data(all_examples)
    examples = select_examples(all_examples, excluded)
    click.echo(f"{len(examples)} training examples, excluded: {', '.join(excluded) or 'none'}")

    if dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.base_model, revision=config.revision or None)
        features = [build_features(example, tokenizer, config.max_sequence_length) for example in examples]
        for f in features:
            click.echo(f"  {f['id']}: {len(f['input_ids'])} tokens ({f['prompt_tokens']} prompt)")
        click.echo("\nFirst example as the model sees it:\n" + serialize(examples[0], tokenizer)[1])
        return

    check_adapter_dir(config.adapter_path, overwrite)
    check_record_path(config.adapter_path, overwrite)
    record = train(config, examples, excluded, log=click.echo)
    copy = save_record(record, config.adapter_path)
    click.echo(f"adapter saved to {config.adapter_path}; run summary copied to {copy}")


@cli.command("reload")
@click.option("--example", "example_id", default="train-refund-01", show_default=True, help="A TRAINING example id.")
@click.option("--adapter-path", default=None)
def reload_command(example_id, adapter_path):
    """Load the saved adapter and answer one training question.

    This only shows that the adapter loads and runs. It is not evidence that it helps.
    """
    load_dotenv()
    path = adapter_path or os.getenv("ADAPTER_PATH", TrainingConfig().adapter_path)
    example = next((e for e in load_training() if e["id"] == example_id), None)
    if example is None:
        raise click.UsageError(f"{example_id} is not a training example id")
    generator = LocalGenerator(
        os.getenv("BASE_MODEL", TrainingConfig().base_model),
        os.getenv("BASE_MODEL_REVISION", ""),
        adapter_path=path,
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "80")),
    )
    click.echo(f"question: {example['question']}")
    click.echo(f"reply with adapter: {generator(format_prompt(example['context'], example['question']))}")
    click.echo("(the adapter loaded and ran; this says nothing yet about whether it helps)")


if __name__ == "__main__":
    cli()
