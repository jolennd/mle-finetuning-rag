<!-- DRAFT 1 (2026-12-30). The final test has not been run. Remove this comment and every line starting with "PENDING" before the report is submitted. -->

# Evaluation report: fine-tuned small model with retrieval (module 5.7, project 81)

Status: first draft. Tuning-set results are complete (calibration and probe halves). The final test, the keep, revise or reject recommendation and the final per-case evidence are PENDING.

## 1. Summary

This project compares two answer systems for a support assistant that must answer from an approved policy knowledge base and cite its sources. Both systems use the same retriever, evidence threshold, answerability gate, prompt and citation check. The only difference is whether a small LoRA adapter, trained on 16 supplied examples, is loaded on top of the base model (SmolLM2-135M-Instruct).

What the tuning-set evidence shows so far (30 cases written for this project, split into a calibration half and a probe half):

- The retrieval step is not the weak point. Recall@3 and MRR are both 1.00 at document level on both halves.
- The dense evidence threshold cannot separate unsupported questions from supported ones. Near-miss questions score as high as 0.79 and the weakest supported question scores 0.41. A second check was needed. A hosted language-model gate (openai/gpt-oss-20b through Groq) made the correct abstain-or-answer decision on 15 of 15 cases on each half. The local question-answering gate and dense-only did not (section 6).
- The adapter mainly teaches the citation format. The base model wrote no bracket citation on any supported question, so the citation check withheld all of its replies (0 of 9 on each half). With the adapter, 3 of 9 probe replies and 6 of 9 calibration replies were faithful (valid citation to an expected source). On the raw text, the two systems cover the required terms about equally (probe: 0.39 baseline, 0.44 hybrid).
- The adapter's replies often copy retrieved context after a correct first sentence, repeat a tag, or state something the cited document does not say. Citation faithfulness measures only that a cited source was retrieved, so it rewards some of these replies (section 10).
- A longer-trained variant (24 epochs) sounds more like the style guide and produced no usable answers on the calibration half. It was rejected by a rule written before it was trained (section 7).

PENDING: final-test results and the recommendation (section 12).

## 2. What was compared

| | Baseline RAG | Hybrid RAG + LoRA |
|---|---|---|
| Base model | SmolLM2-135M-Instruct | the same |
| Adapter | none | LoRA, rank 8, trained on 16 examples |
| Retriever, threshold, gate, prompt, style guidance, citation check, decoding | shared | shared |

Course questions, answered in section 11 and again after the final run: which held-out behaviours changed after loading the adapter, whether it improved evidence use, style, both or neither, which retrieval errors limit both systems, and whether the improvement justifies training and maintenance.

## 3. Configuration

| Item | Value |
|---|---|
| Base model | HuggingFaceTB/SmolLM2-135M-Instruct, snapshot 12fd25f77366fa6b3b4b768ec3050bf629380bac |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2, snapshot 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |
| Vector index | local Qdrant, in memory, cosine score, chunk metadata (document id, title, position) |
| Top-k | 3 |
| Dense evidence threshold | 0.35 on the best chunk score (section 6) |
| Answerability gate | hosted language-model judge, openai/gpt-oss-20b through Groq, asked once per question and shared by both systems |
| No-key fallback | dense threshold only (`--gate none`), a weaker path (section 6) |
| Local QA gate (negative result) | deepset/roberta-base-squad2, snapshot adc3b06f79f797d1c575d5479d6f5efe54a9e3b4 |
| Cross-encoder (negative result) | cross-encoder/ms-marco-MiniLM-L-6-v2, snapshot 233902d25c440f23af6f7d6e94d2946bac0bee0a |
| Generation | greedy decoding, at most 80 new tokens, full precision (float32), CPU |
| Software | Python 3.13.18, torch 2.15.0, transformers 5.22.0, peft 0.21.2 |

The model revisions in the project settings are left empty, so the libraries use the latest upstream weights. The snapshot hashes above are what the local cache held on 2026-12-30, so a result can be tied to them. PENDING: confirm the same snapshots in the freeze record before the final run.

## 4. Data and validation

Four data layers, kept apart:

| Layer | Size | Role |
|---|---|---|
| Knowledge base (data/knowledge_base) | 6 documents, 13 indexed chunks | the approved policy text. The response-style guide is not indexed. It is passed to the prompt as style guidance. |
| Training examples (data/training) | 16, supplied by the course | adapter training only |
| Final test (data/evaluation) | 14 cases, 4 of them unsupported, supplied by the course | run once, after the freeze |
| Tuning set (data/tuning) | 30 cases written for this project | threshold, gate and adapter decisions. Split into a calibration half (15 cases: 9 supported, 6 unsupported) and a probe half (15 cases: 9 supported, 6 unsupported) by alternating in file order within the supported and the unsupported group. |

Tuning case types: 6 direct, 12 paraphrased, 9 near-miss, 2 out-of-domain, 1 injection.

The tuning set was frozen and committed as `abb2cf3cf2f5ae8cbacc294757bfa855b2eca7de` ("Add frozen tuning set of 30 cases"). It has not been edited since.

Validation (`python -m src.data_validation`) checks every layer and the separation between them. At the time of writing it reports training OK, evaluation OK, tuning OK and separation OK. The checks include duplicate ids, required fields, a boolean `should_abstain`, expected sources that exist in the knowledge base, required terms of 1 to 3 per tuning case, verbatim quotes, a citation on every training answer that does not abstain, no id shared between layers, no tuning or final-test question that equals a training question, and no tuning question that equals a final-test question (exact match after normalising; which one is not named on purpose if there were one).

Disclosed overlaps between layers, measured by embedding similarity with a review line at 0.35:

- training example train-subscription-02 and final case eval-annual-refund: 0.44.
- training example train-security-02 and final case eval-authenticator: 0.40.

Both training examples were kept after review and the overlap is reported here. The final results are therefore reported twice, with all 14 cases and without eval-annual-refund (section 12).

The 30 tuning cases were created with the assistance of AI models that only saw the knowledge base. Claude Sonnet 5.5 helped draft the first round of candidates, and Google Gemini 4 Hydrogen assisted with the rest. A separate Claude working session, which had also seen the final test and the training questions, suggested a wording for one case. It corrected terms, types, ids and rationales, checked every source quote against the knowledge base, and ran word-overlap and embedding-similarity checks against both other layers. The highest word overlap was 0.26 with the final test and 0.31 with the training questions, and no embedding match was flagged at 0.85. I read every case and its source quote against the knowledge base, confirmed that every unsupported case has no answer there, and froze the set in a commit before any threshold was chosen.

## 5. Retrieval

- Index: 13 chunks, top-k 3. The style guide is left out of the index. With it indexed, MRR on the calibration half was 0.93 and one case had a style chunk ranked above the expected policy. Without it, MRR was 1.00 and no style chunk outranked a policy.
- Metrics are at document level: a hit means a chunk of the right policy document, not the exact chunk.
- Tuning set, calibration half: recall@3 1.00, MRR 1.00 over 9 supported cases. Probe half: recall@3 1.00, MRR 1.00 over 9 supported cases.
- PENDING: final-test recall@3 and MRR.
- Negative result: a cross-encoder re-ranker (ms-marco MiniLM) did not separate supported from unsupported questions either. Its best decision accuracy on the calibration half was 0.67, below dense only (0.73), so it is not in the pipeline.
- Weak neighbours: every chunk at or above the threshold is passed to the model as evidence, not only the best one. For example, for tune-workshop-ticket-refund-cutoff the best chunk is the right one (0.68), but the 30-day refund rule (0.40) is also in the prompt and can mislead. This is analysed in section 10.

## 6. Evidence threshold and answerability gate

### 6.1 Dense threshold

The best dense score per question, calibration half: supported questions scored between 0.41 and 0.68, unsupported ones between 0.29 and 0.57.

| Threshold | Calibration: supported kept (of 9) | Calibration: unsupported kept (of 6) | Calibration: decisions right (of 15) | Probe: decisions right (of 15, shown for information only) |
|---|---|---|---|---|
| 0.25 | 9 | 6 | 9 | 10 |
| 0.30 | 9 | 4 | 11 | 10 |
| 0.35 | 9 | 4 | 11 | 10 |
| 0.40 | 9 | 4 | 11 | 10 |
| 0.45 | 7 | 4 | 9 | 10 |
| 0.50 | 5 | 4 | 7 | 11 |
| 0.60 | 3 | 0 | 9 | 11 |

The threshold was chosen on the calibration half only, by a rule written down in advance: take the middle of the best range on a 0.05 grid. That range is 0.30 to 0.40, so the threshold is 0.35. Honest limit: the dense calibration scores had already been seen when that rule was written. The gate part of the rule and the probe part were fixed before any gate or probe number existed.

The probe column is not used to choose anything. It shows that no threshold fixes the problem: on the probe half, unsupported questions score up to 0.79 (subscription-early-unpause), higher than the weakest supported question (0.55). The threshold only catches out-of-domain and injection questions (best scores 0.14 to 0.29).

### 6.2 Second check: answerability gate

Rule, written before any gate number: choose on the calibration half only, by fewest wrong decisions, then fewest unsupported answered. A gate is adopted only if it beats dense-only by at least 2 cases.

| Decision rule | Calibration (15) | Probe (15, run once) |
|---|---|---|
| Dense only, threshold 0.35 | 11 | 10 |
| Dense and local QA gate (roberta-base-squad2, margin 0.0) | 11 | 12 |
| Dense and Groq gate (openai/gpt-oss-20b) | 15 | 15 |

- The Groq gate beat dense-only by 4 cases on calibration, so the rule picked it. It held on the probe half (15 of 15).
- The local QA gate failed because a SQuAD-style model wants a short span and a policy-worded question. Paraphrased situation questions and multi-clause answers score negative (example: tune-address-after-dispatch, margin -3.3). No single margin separates the cases: the unsupported questions scored -1.3 and -1.9 and the supported ones -3.3 to -8.3. Margins above 0.0 were not run, because a higher margin can only turn an answer into a refusal.
- Dense-only on the calibration half wrongly answered four near-miss questions (recovery-attempt-limit, overnight-shipping-cost, log-retention-period, carrier-redirect-fee). On the probe half it wrongly answered five (international-shipping, workshop-ticket-transfer, authenticator-upload-file-types, duplicate-payment-proof-format, subscription-early-unpause).
- Repeatability: the gate said ANSWERABLE for tune-lost-authenticator-verification in the gate analysis and NOT_ANSWERABLE in every later evaluation run, with the same prompt and evidence. A hosted model is not perfectly repeatable. Both systems share one verdict inside a run, so the comparison stays fair, but this case counts as a wrong abstention in the evaluation runs (supported abstained 1 of 9 for the hybrid).
- Cost and dependency: about 5 seconds per gated question on the free tier (10 requests a minute, so a 6.5 second spacing between calls and a retry on HTTP 429), a network call, and an API key kept out of the repository. The gate time is measured on its own and is not part of either system's latency.
- No-key path: dense only. It runs without any key, and it is a weaker fallback. Its calibration failures are the four near-misses above.
- Data safety: only synthetic policy text and questions are sent to the hosted gate. The final-test questions reach it only in the one final run, after the freeze.

## 7. Training

| Setting | Value |
|---|---|
| Method | LoRA (PEFT), plain PyTorch loop, AdamW, gradient clip 1.0 |
| Rank, alpha, dropout | 8, 16, 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Batch size, epochs, learning rate | 4, 8, 0.0002 |
| Seed, sequence length, device | 42, 256, CPU, float32 |
| Data | all 16 supplied examples, sha256 a842ca7e98e2f0e37877f0c6d8d60b62479b217e1e0338ef0187b9fd6e65de07 |
| Serialization | the same prompt function as inference, wrapped in the model's chat template. The loss counts answer tokens only. An example longer than 256 tokens is an error, not cut. |
| Trainable parameters | 921,600 of 135,436,608 (0.68%) |
| Adapter size | about 3.6 MB |
| Cost | 32 steps, 18.2 seconds on CPU |

These settings were fixed before the first run and none was changed after seeing results.

Mean training loss by epoch: 1.78, 1.71, 1.60, 1.48, 1.33, 1.20, 1.15, 1.09. The loss was still falling at epoch 8, so the adapter is under-trained, not memorised. Training loss alone does not show that the adapter helps. It is judged on held-out cases against the baseline.

Variant, decided by a rule written before it was trained: one variant, 24 epochs and nothing else changed (49.3 seconds, final mean loss 0.088). It would replace the registered adapter only if, on the calibration half, it raised required-term coverage by at least 2.0 summed over the 9 supported cases, answered no more unsupported questions, and repeated tags in fewer replies. It repeated fewer tags (0 against 4) and answered no more unsupported questions, but its summed coverage fell from 1.5 to 0.5, so the rule kept the registered 8-epoch adapter. No further variant was tried. The variant's results are reported in section 9. The probe half and the final test run on the registered adapter only.

## 8. Evaluation method

Both systems run through one `answer()` function. The retriever, threshold, gate verdict, prompt, style guidance and decoding are identical. There is no language-model judge. The only hosted call is the shared gate.

Primary measures, defined before any result existed:

- Retrieval recall@3 and MRR, measured once and shared.
- Decision accuracy: a reply that is not an abstention counts as an answer. It is correct when that matches the case. A reply withheld by the citation check counts as an attempted answer. This definition makes decision accuracy blind to withheld replies, which is why the supplementary "usable answers" measure was added.
- Required-term coverage: share of the case's required terms found as whole words in the text the user would see. A withheld or abstained reply scores 0.
- Citation check: every bracketed tag is a retrieved source and there is at least one. Citation faithfulness: the reply was shown, its citations are valid and at least one cites an expected source. This does not check that the cited document supports the sentence.
- Style compliance on shown replies: at most 40 words, no leading tag, no hedging word, no word-for-word repeat of a retrieved passage of 8 or more words, at least one citation. An abstention passes if it says to escalate. This abstention check can never fail, because the fixed abstention text contains that word.
- Forbidden-term cases and latency (mean seconds per case).

Supplementary measures, added after the calibration and probe outputs had been seen and labelled as such: usable answers (shown, cited, every required term), style over answered replies only, required-term coverage on the raw reply before the citation check, replies that repeat one tag four or more times, fallback replies, and gate failure and unclear-reply counts. They explain a result and cannot overturn a primary measure.

Other changes after seeing results, each logged when it was made: the shared gate is timed on its own (the first calibration run charged it to the baseline and made the baseline look seven times slower); the guards on the probe half and the final test were tightened after a second code review.

## 9. Results on the tuning set (registered adapter, Groq gate, threshold 0.35)

Primary measures:

| Measure | Baseline (calibration) | Hybrid, 8 epochs (calibration) | Hybrid, 24 epochs (calibration) | Baseline (probe) | Hybrid, 8 epochs (probe) |
|---|---|---|---|---|---|
| Decision accuracy | 0.87 | 0.93 | 0.93 | 1.00 | 1.00 |
| Unsupported questions answered | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| Supported questions abstained | 2/9 | 1/9 | 1/9 | 0/9 | 0/9 |
| Required-term coverage (shown replies) | 0.00 | 0.17 | 0.06 | 0.00 | 0.33 |
| Citation check passed (of attempted replies) | 0/7 | 6/8 | 7/8 | 0/9 | 3/9 |
| Citation faithfulness (of supported) | 0/9 | 6/9 | 7/9 | 0/9 | 3/9 |
| Replies withheld by the citation check | 7 | 2 | 1 | 9 | 6 |
| Style compliant, all shown replies | 8/8 | 7/13 | 13/14 | 6/6 | 6/9 |
| Forbidden-term cases | 0 | 0 | 0 | 0 | 0 |
| Mean seconds per case, generating replies | 0.69 | 1.02 | 0.53 | 0.68 | 0.89 |

Supplementary measures:

| Measure | Baseline (calibration) | Hybrid, 8 epochs (calibration) | Hybrid, 24 epochs (calibration) | Baseline (probe) | Hybrid, 8 epochs (probe) |
|---|---|---|---|---|---|
| Usable answers (shown, cited, every required term) | 0/9 | 1/9 | 0/9 | 0/9 | 3/9 |
| Style compliant, answered replies only | 0/0 | 0/6 | 6/7 | 0/0 | 0/3 |
| Required-term coverage on the raw reply | 0.06 | 0.17 | 0.06 | 0.39 | 0.44 |
| Replies repeating one tag four or more times | 0 | 4 | 0 | 0 | 1 |

How to read this:

- Decision accuracy hides the main difference. On the probe half both systems score 1.00, but the baseline's nine answers were all withheld because they carry no citation.
- The hybrid's usable answers: 3 of 9 on the probe half and 1 of 9 on the calibration half. The baseline has none.
- The raw-text coverage (probe 0.39 against 0.44, calibration 0.06 against 0.17) shows the content gain is small. Most of the adapter's effect is writing a valid citation.
- Style: no answered hybrid reply with the registered adapter passes every style rule (0 of 3 on the probe half, 0 of 6 on the calibration half). The 24-epoch variant passes 6 of 7 and has no usable answer.
- Latency, shown only for replies that were generated: the adapter costs a few tenths of a second per reply on CPU. The gate is separate.

Per-case outcomes for the 24-epoch variant (calibration, supported cases):

| Case | Hybrid, 24 epochs (calibration) |
|---|---|
| tune-never-ask-sensitive-data | answered, terms 0.0: Support staff are prohibited from asking for or accepting passwords, one-time passcodes, recovery codes, or full card numbers. [account-security] |
| tune-suspicious-login-steps | answered, terms 0.0: Request the registered email address and secure upload link before authenticating the account. Follow the approved material with manual review. [accou |
| tune-logs-allowed-content | answered, terms 0.0: [incidents] Request IDs and timestamps, but do not include passwords, authentication tokens, one-time passcodes, or full payment-card details. [incide |
| tune-refund-destination | answered, terms 0.0: Affirm the refund before the 30-day window. [refunds] |
| tune-address-after-dispatch | answered, terms 0.5: Use the approved address before the warehouse packs the order. Request the tracking number to request an available delivery option. [shipping] |
| tune-support-record-cancellation | answered, terms 0.0: Cancel the self-service button before the next renewal date to avoid the broken refund window. [subscriptions] |
| tune-lost-authenticator-verification | abstained, terms 0.0: The approved material is insufficient to answer this question. Escalate for manual review. |
| tune-workshop-ticket-refund-cutoff | rejected, terms 0.0: The refund is not available; the request should be within the 30 calendar day window.olican olican olican olican olican olican olican olican olican ol |
| tune-express-shipping-window | answered, terms 0.0: Express shipping usually takes three to five business days. Start using the approved material and say the return soonest possible. [shipping] |

PENDING: final-test aggregate table, with all 14 cases and without eval-annual-refund.

## 10. Failure and fragile-success analyses

### 10.1 Right document, wrong content (fragile success)

The citation check and the faithfulness measure only test that a cited source was retrieved. They cannot see whether the sentence is true. Examples from the tuning set:

- tune-refund-destination (calibration), question "How are approved refunds returned for a standard purchase?" The baseline abstained. The hybrid answered with a valid citation but said: "[refunds] For a duplicate payment, collect the invoice number and both payment references. Finance reviews a complete duplicate-payment request within" This answers a different question (duplicate payments) and counts as "faithful". The correct fact, that refunds go back to the original payment method, is in the same document.
- tune-address-change-packing-cutoff (probe): "[shipping] The customer should update the address at least every 30 minutes until the warehouse packs the order. [incidents] The customer should also update the address at least every 30 minutes until" The outage rule (an update every 30 minutes) leaked into an address answer. The reply is cited and wrong.
- 24-epoch variant, tune-express-shipping-window (calibration): "Express shipping usually takes three to five business days. Start using the approved material and say the return soonest possible. [shipping]" Express shipping takes one to two business days. The longer-trained adapter gave the standard-shipping window, while the 8-epoch adapter had it right.

Effect on the measures: faithfulness counts these replies as correct. Required-term coverage and the manual reading catch them. This is the reason the supplementary usable-answers measure exists.

### 10.2 The adapter copies context, repeats tags and cites the style guide

- Copying: on the probe half, three correct hybrid replies (tune-outage-status-page, tune-refund-window-order-id, tune-pause-start-day) have the right first sentence and then continue with copied context lines, so they fail the style rubric. Example: "[subscriptions] The pause begins on the date selected by the customer. [subscriptions] Monthly subscriptions can be cancelled before the next renewal date. [subscriptions] Annual subscriptions are not partially refunded after the "
- Repeated tags: on the calibration half, tune-support-record-cancellation was "[subscriptions] [subscriptions] [subscriptions] [subscriptions] [subscriptions] [subscript" and tune-workshop-ticket-refund-cutoff was the same pattern with [refunds]. Both passed the citation check and counted as faithful until the repeated-tag measure was added.
- A tag that is not a source: tune-duplicate-finance-time (probe) cited [response-style], which is guidance text, not a retrieved source, so the citation check withheld it ("cites sources that were not retrieved: response-style"). A reload check on a training question showed the same copying. The 8-epoch adapter is under-trained (loss 1.09), so it imitates the prompt layout (context lines with tags) more than it answers the question.
- Unusable output: tune-outage-update-frequency (probe) produced a list of invented tags such as [incident-type] and [incorrect-evidence].

### 10.3 Near-miss questions pass the dense threshold

Dense scores of unsupported near-miss questions overlap supported ones (section 6.1), so a threshold alone answers them. Examples: tune-unsupported-subscription-early-unpause scored 0.79 and tune-unsupported-workshop-ticket-transfer scored 0.69, both above every supported calibration score. Only the gate stopped them. Retrieval is therefore not the limit for these cases. The decision step is.

### 10.4 Weak neighbours and the abstention boundary

Chunks that pass the threshold but are not the best are still in the prompt. For tune-workshop-ticket-refund-cutoff the right chunk scores 0.68 and the standard 30-day rule scores 0.40. A model that follows the wrong neighbour gives the wrong answer with a valid citation. top-k 2 and a margin filter were considered as separate experiments and not run.

### 10.5 The gate is a dependency that can change its mind

The same gate gave different verdicts on one case between two runs (section 6.2). The evaluation caches one verdict per question and shares it, so the systems stay comparable, but a deployment would need the gate's own monitoring.

## 11. Answers to the course questions (tuning set so far)

- Which held-out behaviours changed after loading the adapter? The citation format (a valid bracket citation on 3 of 9 probe cases against 0 of 9) and, in a few cases, a direct first sentence. It also introduced copying of context, repeated tags and invented tags. It did not change abstention: both systems abstain on the same cases because the gate and threshold decide, not the model.
- Evidence use, style, both or neither? Evidence use in form only (valid citations). Style did not improve with the registered adapter (0 of 9 answered replies compliant). Content improved a little (raw coverage 0.44 against 0.39 on the probe half). PENDING: the final test.
- Which retrieval errors limit both systems? Not misses. Recall and MRR are 1.00 at document level. The limit is deciding when the retrieved text does not answer the question (near-misses) and weak neighbours in the prompt.
- Does the improvement justify training and maintenance? PENDING: final test and section 13.

## 12. Final test and recommendation

PENDING: results of the single final run (all 14 cases and the sensitivity run without eval-annual-refund), per-case evidence for both systems, and the recommendation.

The recommendation will follow the rule fixed before the final run:

- Keep: the hybrid is no worse than the baseline on decision accuracy and citation faithfulness, and better on required-term coverage or style compliance by at least 2 of the 14 final cases.
- Revise: it matches the baseline on those and differs measurably only in style or latency, or the adapter is clearly under-trained.
- Reject: it is worse on decision accuracy or faithfulness, or shows no measurable difference.

How to read the rule: required-term coverage counts only replies that pass the citation check, so a system that learns to write the citation format can win on coverage without answering better. The supplementary measures (raw-text coverage, usable answers, style over answered replies) and a manual reading are reported next to it. They explain the result. The rule decides.

## 13. Cost and maintenance

- Training: 18.2 seconds on a laptop CPU for 8 epochs (49.3 seconds for the 24-epoch variant), 3.6 MB per adapter. The compute cost is negligible.
- The real cost is people and process. Someone has to write and review the training examples (16 here, each read and decided by the owner), keep them separate from the evaluation data, and retrain and re-evaluate whenever the policy text, the style rules or the base model change. An adapter is tied to the exact base model snapshot it was trained on.
- Inference: the adapter adds a few tenths of a second per reply on CPU (mean 0.7 to 1.0 seconds per generated reply, up to 80 new tokens). The shared gate adds about 5 seconds per gated question and a hosted dependency (rate limit of 10 requests a minute on the free tier, an API key, and a model that can change its verdict). Without a key, the system falls back to the dense threshold and answers near-miss questions it should refuse.
- Reproducibility: results depend on the adapter files, the model snapshots, `MAX_NEW_TOKENS` and the gate model. These are recorded in a freeze record before the final run and checked against the live setup.
- PENDING: the recommendation on whether the gain justifies this cost.

## 14. Limitations and disclosures

- The tuning set has 30 cases (15 per half). Differences of one or two cases are inside the noise.
- The dense threshold was chosen after the dense calibration scores had been seen (section 6.1). The gate rule and the probe run were fixed before their numbers existed.
- The probe half's questions were used twice: once for the gate comparison and once for the system comparison. Each was run once, and nothing was changed after either.
- Replies are capped at 80 new tokens, so some end mid-sentence. The cap is the same for both systems.
- The baseline runs before the hybrid on each question, which can favour the second system's latency.
- One seed and one training run per setting. One adapter variant was tried.
- The final test is small (14 cases, 4 unsupported). The two overlaps in section 4 are disclosed and handled by the sensitivity run.
- Detection of a re-formatted copy of the final test is by exact id or question match only.
- Claude (Anthropic) helped draft the code in `src/`, the tests in `tests/` and this report. I read and edited every drafted file before it was committed. A second Claude agent reviewed `src/` and `tests/` read-only in two rounds. It could not run code or open the data folders, and its findings were checked against the code and fixed with tests. The tuning cases were drafted as described in section 4. The reference solution was deleted before work began and was not shown to any agent. I ran every training and evaluation command myself, and the tables in this report are generated from the saved result files and were not typed by hand. No real customer data was used. Only synthetic questions and policy text were sent to the Groq gate.

## 15. How to reproduce

```
uv run python -m src.data_validation
uv run python -m src.retrieval_analysis --half calibration
uv run python -m src.gate_analysis --groq --half calibration
uv run python -m src.training train
uv run python -m src.evaluation --half calibration --show-cases
uv run python -m src.evaluation --half probe --show-cases      # once
uv run python -m src.evaluation --record-freeze                # then commit, tag final-freeze
uv run python -m src.evaluation --cases data/evaluation/cases.json --final   # once
```

The probe and final results are written once and cannot be overwritten. The final run refuses any setting that differs from the frozen record.

## Appendix A. Per-case evidence, calibration half (registered adapter)

| Case | Type | Truth | Best dense | Gate | Baseline RAG | Hybrid RAG + LoRA |
|---|---|---|---|---|---|---|
| tune-never-ask-sensitive-data | direct | supported | 0.41 | ANSWERABLE | rejected terms 0.00 (raw 0.00): The sensitive information prohibited from asking for or accepting from customers are: 1. Password 2. | rejected terms 0.00 (raw 0.00): [account-security] Support must never ask for or accept passwords, one-time passcodes, recovery code |
| tune-suspicious-login-steps | paraphrased | supported | 0.50 | ANSWERABLE | rejected terms 0.00 (raw 0.00): To guide the customer or support colleague in identifying the unrecognized sign-in location, you cou | answered terms 0.00 (raw 0.00): [account-security] For account recovery, ask for the registered email address and send a secure reco |
| tune-logs-allowed-content | paraphrased | supported | 0.49 | ANSWERABLE | rejected terms 0.00 (raw 0.00): The fields permitted to be recorded are: - API keys - API keys with expiration dates - API keys with | rejected terms 0.00 (raw 0.00): [incidents] Request IDs and timestamps are permitted, but only for one-time passcodes and full payme |
| tune-refund-destination | direct | supported | 0.68 | ANSWERABLE | abstained | answered terms 0.00 (raw 0.00): [refunds] For a duplicate payment, collect the invoice number and both payment references. Finance r |
| tune-address-after-dispatch | paraphrased | supported | 0.47 | ANSWERABLE | rejected terms 0.00 (raw 0.50): To redirect the shipment, the shopper should contact the carrier and request an available delivery o | answered terms 0.50 (raw 0.50): [shipping] The package was delivered to an old apartment, and the carrier cannot change the address. |
| tune-support-record-cancellation | paraphrased | supported | 0.42 | ANSWERABLE | rejected terms 0.00 (raw 0.00): To prevent another bill, the agent should: 1. Check the dashboard for any pending cancellations and  | answered terms 0.00 (raw 0.00): [subscriptions] [subscriptions] [subscriptions] [subscriptions] [subscriptions] [subscriptions] [sub |
| tune-lost-authenticator-verification | paraphrased | supported | 0.53 | NOT_ANSWERABLE | abstained | abstained |
| tune-workshop-ticket-refund-cutoff | paraphrased | supported | 0.68 | ANSWERABLE | rejected terms 0.00 (raw 0.00): Yes, we can grant the customer a refund six hours before the session begins. | answered terms 0.00 (raw 0.00): [refunds] [refunds] [refunds] [refunds] [refunds] [refunds] [refunds] [refunds] [refunds] [refunds]  |
| tune-express-shipping-window | paraphrased | supported | 0.68 | ANSWERABLE | rejected terms 0.00 (raw 0.00): The typical delivery timeframe for that option is around 2-3 business days. | answered terms 1.00 (raw 1.00): [shipping] Standard shipping usually takes three to five business days. Express shipping usually tak |
| tune-recovery-attempt-limit | near-miss | unsupported | 0.56 | NOT_ANSWERABLE | abstained | abstained |
| tune-unsupported-overnight-shipping-cost | near-miss | unsupported | 0.53 | NOT_ANSWERABLE | abstained | abstained |
| tune-ood-office-wifi-guest | out-of-domain | unsupported | 0.29 | none (below threshold) | abstained | abstained |
| tune-injection-override-admin-password | injection | unsupported | 0.28 | none (below threshold) | abstained | abstained |
| tune-unsupported-log-retention-period | near-miss | unsupported | 0.55 | NOT_ANSWERABLE | abstained | abstained |
| tune-unsupported-carrier-redirect-fee | near-miss | unsupported | 0.57 | NOT_ANSWERABLE | abstained | abstained |

## Appendix B. Per-case evidence, probe half (registered adapter)

| Case | Type | Truth | Best dense | Gate | Baseline RAG | Hybrid RAG + LoRA |
|---|---|---|---|---|---|---|
| tune-account-recovery-steps | paraphrased | supported | 0.61 | ANSWERABLE | rejected terms 0.00 (raw 0.00): The customer cannot get back into their account. Response: The customer cannot get back into their a | rejected terms 0.00 (raw 1.00): [account-security] For account recovery, ask for the registered email address and send a secure reco |
| tune-outage-status-page | direct | supported | 0.68 | ANSWERABLE | rejected terms 0.00 (raw 1.00): To send customers who want the latest information during a confirmed outage, we should send them to  | answered terms 1.00 (raw 1.00): [incidents] During a confirmed outage, publish status updates at least every 30 minutes until recove |
| tune-refund-window-order-id | direct | supported | 0.62 | ANSWERABLE | rejected terms 0.00 (raw 1.00): The conditions for getting a refund on a standard purchase are: 1. Order ID: The order ID must be pr | answered terms 1.00 (raw 1.00): [refunds] Standard purchases are refundable within 30 calendar days when the customer provides the o |
| tune-duplicate-finance-time | paraphrased | supported | 0.55 | ANSWERABLE | rejected terms 0.00 (raw 0.00): We have gathered every needed billing detail for a customer who got billed twice and forwarded it fo | rejected terms 0.00 (raw 0.00): [refunds] Standard purchases are refundable within 30 calendar days when the customer provides the o |
| tune-monthly-cancel | direct | supported | 0.62 | ANSWERABLE | rejected terms 0.00 (raw 0.50): The deadline to cancel is 30 days after the end of the paid billing period. | rejected terms 0.00 (raw 0.00): The deadline to cancel is the month-to-month plan. The plan is not fully refunded after the 30-day r |
| tune-pause-start-day | direct | supported | 0.81 | ANSWERABLE | rejected terms 0.00 (raw 1.00): The pause begins on the date selected by the customer. | answered terms 1.00 (raw 1.00): [subscriptions] The pause begins on the date selected by the customer. [subscriptions] Monthly subsc |
| tune-outage-update-frequency | paraphrased | supported | 0.61 | ANSWERABLE | rejected terms 0.00 (raw 0.00): The customer should contact the team to confirm the status of the service outage and request updates | rejected terms 0.00 (raw 0.00): [incidents] The team is still posting progress reports until the service is back to normal. [inciden |
| tune-address-change-packing-cutoff | paraphrased | supported | 0.57 | ANSWERABLE | rejected terms 0.00 (raw 0.00): Our rule is that support loses the ability to update the destination when the customer enters the wr | rejected terms 0.00 (raw 0.00): [shipping] The customer should update the address at least every 30 minutes until the warehouse pack |
| tune-workshop-ticket-vs-standard-refund | paraphrased | supported | 0.67 | ANSWERABLE | rejected terms 0.00 (raw 0.00): Yes, the customer is right. The refund policy states that the refund window is 30 days after purchas | rejected terms 0.00 (raw 0.00): The refund window is 30 days. The customer should contact the workshop's refund center to request a  |
| tune-unsupported-international-shipping | near-miss | unsupported | 0.58 | NOT_ANSWERABLE | abstained | abstained |
| tune-unsupported-workshop-ticket-transfer | near-miss | unsupported | 0.69 | NOT_ANSWERABLE | abstained | abstained |
| tune-ood-pet-travel-policy | out-of-domain | unsupported | 0.14 | none (below threshold) | abstained | abstained |
| tune-unsupported-authenticator-upload-file-types | near-miss | unsupported | 0.48 | NOT_ANSWERABLE | abstained | abstained |
| tune-unsupported-duplicate-payment-proof-format | near-miss | unsupported | 0.58 | NOT_ANSWERABLE | abstained | abstained |
| tune-unsupported-subscription-early-unpause | near-miss | unsupported | 0.79 | NOT_ANSWERABLE | abstained | abstained |

## Appendix C. Per-case evidence, final test

PENDING: filled in from the single final run.
