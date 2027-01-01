# Fine-Tuning + RAG Project: Northstar support assistant

A fictional customer-support assistant for Northstar. It retrieves approved policy text,
answers in a short evidence-aware reply with citations, and abstains when the policies do
not answer the question. Two answer paths share the same retriever, prompt, threshold and
answerability gate. They differ in one thing only: whether a locally trained LoRA adapter
is loaded on the base model. The project measures whether that adapter adds enough value to
justify its training, deployment and maintenance cost.

It combines earlier work on retrieval-augmented generation (RAG), vector search and
parameter-efficient fine-tuning, with a real local fine-tuning run and a measured comparison
against a baseline RAG system.

## Learning Objectives

- Build a hybrid RAG + LoRA system with a real, locally trained adapter.
- Benchmark the hybrid system against a baseline RAG pipeline on the same
  held-out cases.
- Separate retrieval quality from answer relevance, faithfulness, response
  style, and abstention behavior.
- Decide whether adaptation adds enough value to justify its training,
  deployment, and maintenance cost.

## Architecture

```mermaid
flowchart LR
    P["6 policy documents"] --> C["Chunk + embed (MiniLM)"]
    C --> Q["In-memory Qdrant index"]
    U["Question"] --> R["Top-3 retrieval"]
    Q --> R
    R --> T{"Dense score >= 0.35?"}
    T -- no --> A["Abstain and escalate"]
    T -- yes --> G{"Groq answerability gate"}
    G -- not answerable --> A
    G -- answerable --> B["Baseline: SmolLM2-135M"]
    G -- answerable --> H["Hybrid: SmolLM2-135M + LoRA"]
    B --> V["Citation check"]
    H --> V
    V --> O["Answer, rejected or fallback"]
```

- **Retrieval:** `sentence-transformers/all-MiniLM-L6-v2`, local Qdrant, 13 indexed chunks. The response-style guide is passed to the model as style guidance and is not indexed.
- **Answerability:** the dense threshold (0.35, chosen on the calibration half of the tuning set) plus a Groq judge (`openai/gpt-oss-20b`) that decides whether the evidence answers this specific question. A local QA-model gate and a cross-encoder rerank were tested and not adopted.
- **Generation:** `HuggingFaceTB/SmolLM2-135M-Instruct`, at most 80 new tokens, the same for both systems.
- **Adapter:** LoRA rank 8, alpha 16, q/k/v/o projections, 8 epochs on the 16 supplied examples (0.68% of parameters trainable, about 3.6 MB).
- **Statuses:** answered, abstained, rejected (citation check failed), simulated, fallback.

| File / Folder                                     | Description                                                                                                                     |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [**Project Description**](project-description.md) | Scenario, milestones, deliverables, and acceptance checklist.                                                                   |
| [**data/knowledge_base**](data/knowledge_base/)   | Approved support policies the assistant may cite.                                                                               |
| [**data/training**](data/training/)               | 16 example support replies for training the LoRA adapter.                                                                       |
| [**data/tuning**](data/tuning/)                   | 30 cases used to choose the threshold and the gate. Frozen at commit `abb2cf3cf2f5ae8cbacc294757bfa855b2eca7de`.                |
| [**data/evaluation**](data/evaluation/)           | 14 labeled questions for the final test. Run once, after the freeze tag. Never used for tuning.                                 |
| [**src**](src/)                                   | Retrieval, answerability gates, generation, training, data validation, evaluation.                                              |
| [**tests**](tests/)                               | 122 tests covering data contracts, retrieval metadata, unsupported questions, citations, gates, training guards and evaluation. |
| [**reports**](reports/)                           | Evaluation report, training run records and evaluation results.                                                                 |
| [**.env.example**](.env.example)                  | Local model and retrieval configuration template.                                                                               |
| [**pyproject.toml**](pyproject.toml)              | Project configuration and dependencies.                                                                                         |
| [**uv.lock**](uv.lock)                            | Dependency lock file.                                                                                                           |

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd mle-finetuning-rag-project`.

### 1. Create the Repository from the Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The first training and evaluation runs download the configured public models from the [Hugging Face Hub](https://huggingface.co/docs/hub/index). The project uses local Sentence Transformers embeddings, Qdrant local mode, and SmolLM2 with PEFT. Model revisions are not pinned. The exact snapshots used are recorded with `uv run python -m src.revisions` and in the freeze record, and are listed in the evaluation report. Set `BASE_MODEL_REVISION` or `EMBEDDING_REVISION` explicitly to pin a revision. Generated adapters, vector storage and the `artifacts/` folder stay out of Git. The evaluation results in `reports/eval_*.json` are committed as evidence. They contain raw model replies to synthetic questions only.

---

### 5. Set Up Environment Variables

Copy the default local model and retrieval settings:

```bash
cp .env.example .env
```

The main system needs a hosted Groq model for the answerability gate. Add these two lines to `.env` with your own values:

```
GROQ_API_KEY=<your key>
GROQ_MODEL=openai/gpt-oss-20b
```

The free tier allows about 10 requests per minute, so runs are paced and a gated question takes about 5 seconds. Without a key, use `--gate none`. Then the dense threshold alone decides. That is a weaker, clearly labelled fallback. Only synthetic questions and policy text are sent to Groq. Real customer data must never go into prompts, logs or live calls.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository. If a key is ever exposed, revoke it in the Groq console.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Select the Python interpreter in `.venv/` created by `uv sync`.

## Commands

Run everything from the project root.

```bash
uv run pytest -q                                   # 122 tests
uv run python -m src.data_validation               # check the data layers
uv run python -m src.retrieval "Can a workshop ticket be refunded 12 hours before?"
uv run python -m src.retrieval_analysis            # recall, MRR, threshold table (tuning set)
uv run python -m src.gate_analysis --half calibration --groq
uv run python -m src.training train --dry-run      # check serialization and lengths
uv run python -m src.training train                # train and save the adapter
uv run python -m src.training reload               # reload the adapter and answer once
uv run python -m src.revisions                     # exact model snapshots in the cache
uv run python -m src.evaluation --simulated --gate none     # dry run, no model, no key
uv run python -m src.evaluation --half calibration          # tuning set, calibration half
uv run python -m src.evaluation --half probe                # probe half, written once
uv run python -m src.evaluation --record-freeze             # freeze record, then tag
uv run python -m src.evaluation --cases data/evaluation/cases.json --final   # once, after the tag
```

The analysis commands refuse the final-test file. The final run needs the freeze tag on the
current commit, a clean working tree and a freeze record that matches the live setup, and its
results file is created only once.

## Results

Tuning set (15 cases per half, registered 8-epoch adapter, Groq gate, threshold 0.35):

| Measure                | Calibration baseline | Calibration hybrid | Probe baseline | Probe hybrid |
| ---------------------- | -------------------- | ------------------ | -------------- | ------------ |
| Decision accuracy      | 0.87                 | 0.93               | 1.00           | 1.00         |
| Unsupported answered   | 0/6                  | 0/6                | 0/6            | 0/6          |
| Required-term coverage | 0.00                 | 0.17               | 0.00           | 0.33         |
| Citation faithfulness  | 0/9                  | 6/9                | 0/9            | 3/9          |
| Usable answers         | 0                    | 1                  | 0              | 3            |

Gate comparison (correct decisions out of 15): on the calibration half, dense threshold only
11, local QA gate 11, Groq gate 15. On the probe half, run once: 10, 12 and 15.

Final test (14 cases, run once on 2027-01-01 after the `final-freeze` tag on commit `edbcaf4`; raw results in `reports/eval_final.json`):

| Measure                      | All 14: baseline | All 14: hybrid | Without eval-annual-refund (13): baseline | 13: hybrid |
| ---------------------------- | ---------------- | -------------- | ----------------------------------------- | ---------- |
| Decision accuracy            | 0.93             | 0.93           | 0.92                                      | 0.92       |
| Unsupported answered         | 0/4              | 0/4            | 0/4                                       | 0/4        |
| Required-term coverage       | 0.00             | 0.40           | 0.00                                      | 0.44       |
| Citation faithfulness        | 0/10             | 5/10           | 0/9                                       | 5/9        |
| Usable answers               | 0/10             | 4/10           | 0/9                                       | 4/9        |
| Style, answered replies only | 0/0              | 0/5            | 0/0                                       | 0/5        |
| Replies repeating a tag      | 0                | 3              | 0                                         | 3          |

The one decision error is `eval-passport`, a supported question that the Groq gate refused. Both systems made it.

## Conclusion

Decision by the rule written before the final run: **keep** the adapter as a candidate, and do not deploy this version. The hybrid is no worse on decision accuracy and citation faithfulness, and it covers every required term in 4 of 14 cases against none for the baseline (the rule asks for at least 2). The same holds without `eval-annual-refund`.

The gain is mostly the citation format. The baseline cites nothing, so the citation check withheld all 9 of its attempted replies. Of the 5 answered hybrid replies, 1 is clean and correct, 2 have a correct first sentence followed by tag loops or copied style text, 1 cites the right policy without stating the verdict, and 1 is only repeated tags. None meets the style rubric. Four more hybrid replies were withheld because they cite the style guide or invent tags. The answer-or-abstain decision comes from the threshold and the Groq gate, and is identical for both systems.

Next experiments, in priority order: stop tag loops at decoding time, present the style guide without a source-like label, retrain with more varied examples, and reduce weak-neighbour contamination. The full analysis and all six experiments are in `reports/evaluation_report.md`.

What the tuning runs showed earlier: the adapter mostly teaches the citation format. Replies
are often cut at the 80-token cap or copy retrieved context after a correct first sentence.
A longer-trained variant (24 epochs) was tried once and rejected by its pre-written rule.
The Groq gate, not the adapter, does most of the abstention work.

## Limits

- Small sets (30 tuning cases, 14 final cases), one seed, one adapter run.
- The dense threshold was chosen after the dense calibration scores had been seen.
- Two training examples overlap with final-test questions above the 0.35 review line (0.44 and 0.40). Both were kept and are disclosed in the report.
- The baseline always runs before the hybrid on each question, so latency comparisons favor the second system slightly.
- Details, per-case tables and failure analysis: [`reports/evaluation_report.md`](reports/evaluation_report.md).

## Deliverables

- reproducible policy ingestion, chunking, embedding, indexing, and retrieval,
- a real local LoRA training command and saved adapter configuration,
- baseline RAG and hybrid RAG + LoRA answer paths using the same retriever,
- citation validation and abstention when evidence is unsupported,
- evaluation code that reports retrieval quality separately from answer
  relevance, faithfulness, style compliance, and decision accuracy,
- `reports/evaluation_report.md` with a per-case comparison, failure analysis,
  threshold decision, and prioritized next experiments,
- tests covering data contracts, retrieval metadata, unsupported questions,
  citations, and the evaluation summaries and result files that the report is built from,
- a concise README explaining architecture, commands, and conclusions.

## References & Further Reading

- [Hugging Face Causal Language Modeling](https://huggingface.co/docs/transformers/tasks/language_modeling)
- [Sentence Transformers Semantic Search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Hugging Face PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)
- [Qdrant Local Quickstart](https://qdrant.tech/documentation/quickstart/)
- [Ragas Metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
