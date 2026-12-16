# Baselines on benchmark v1

Runners that apply each comparison system to the unlabeled benchmark and write one prediction per text,
and a scorer that compares predictions with a label file. Runners never see labels and never write prompt
text; scoring is a separate step.

| System | Runner | Where it runs | Output |
|---|---|---|---|
| Scorpion engine 0.5.1 (rules; optional trained classifier) | `run_scorpion.py` | host Python with the engine | level, action, intervene |
| Microsoft Presidio Analyzer 2.2.366, `AnalyzerEngine()` defaults, `language="en"` | `run_presidio.py` | Docker `scorpion-presidio` | entity types and scores, intervene |
| LLM Guard 0.3.10 (archived 9 Jul 2026), input scanners Anonymize + Secrets | `run_llmguard.py` | Docker `scorpion-llmguard` (Python 3.11, torch 2.0.1 CPU) | per-scanner validity and risk, intervene |
| Local LLM judge, policy in the prompt, Ollama `qwen2.5:7b`, temperature 0, seed 7 | `run_judge.py` | host Python + Ollama | level, intervene |
| Length-only logistic regression (5-fold CV) | `length_baseline.py` | needs labels; run by the scorer side | level, intervene |

`intervene` means the text would not leave unchanged: for Scorpion an action of redact, reroute_local,
block or block_alert; for Presidio any entity at or above the threshold (0.5); for LLM Guard any scanner
marking the prompt invalid; for the judge and the length baseline a level of confidential or top_secret.

## Commands (Windows, repository at C:\scorpion)

The volume uses the absolute path of the repository, so the same lines work in cmd and in PowerShell
(`%cd%` is cmd-only and PowerShell passes it literally). Change `C:\scorpion` if the repository lives elsewhere.

```bat
mkdir results
python baselines\run_scorpion.py --output results\preds_scorpion.jsonl

docker build -f baselines\docker\presidio.Dockerfile -t scorpion-presidio .
docker run --rm -v "C:\scorpion:/work" scorpion-presidio python baselines/run_presidio.py --output results/preds_presidio.jsonl

docker build -f baselines\docker\llmguard.Dockerfile -t scorpion-llmguard .
docker run --rm -v "C:\scorpion:/work" scorpion-llmguard python baselines/run_llmguard.py --output results/preds_llmguard.jsonl

ollama pull qwen2.5:7b
python baselines\run_judge.py --model qwen2.5:7b --limit 50 --output results\preds_judge_qwen2.5-7b.jsonl
python baselines\run_judge.py --model qwen2.5:7b --output results\preds_judge_qwen2.5-7b.jsonl
```

Every runner is resumable: run the same command again after an interruption and it continues. `--ids
benchmark/v1/annotation_ids.txt` restricts a run to the 920-row human-annotation sample; `--limit N` runs
the first N rows only (pilot). Each predictions file has a `.meta.json` next to it with versions, model
digest, policy hash, host and timing.

## Scoring

```bat
python baselines\score_baselines.py --labels benchmark\v1\benchmark_generator_labels.jsonl ^
    results\preds_scorpion.jsonl results\preds_presidio.jsonl results\preds_llmguard.jsonl ^
    results\preds_judge_qwen2.5-7b.jsonl --out results\scores_generator_labels.json
```

Generator labels are provisional. The numbers for the paper come from the adjudicated human labels of the
920-row sample once the annotation round closes.

## Classifier experiment (protocol frozen in the Genome, 10 Dec 2026)

Test set: the 460 expert rows (`benchmark/v1/expert_ids.txt`). Training pool: the other 4,140 rows with
generator labels. Evaluation A (primary) holds each topic out of training in turn; evaluation B trains on
the whole pool. C is chosen by leave-one-topic-out macro-F1 inside the training rows; thresholds stay at 0.5.

```bat
python baselines\classifier_experiment.py --features ngram --name ngram --out results
python baselines\classifier_experiment.py --features embedding --embeddings results\e5_small.npz --name e5small --out results
python baselines\classifier_report.py --labels GOLD_WITH_TEXT.jsonl --reference results\preds_judge_qwen2.5-7b.jsonl ^
    --reference results\preds_length_rev2.jsonl results\preds_clf_ngram_A.jsonl results\preds_clf_ngram_B.jsonl
```

`e5_small.npz` comes from `notebooks/e5_embeddings_benchmark_v1.ipynb` (Colab), which embeds the unlabeled
benchmark and reads no label. The prediction files are scored with `score_baselines.py` like any other system.

## Tests

```bat
python -m pytest -q baselines\tests
```

## Reproducibility notes (16 Dec 2026)

The classifier numbers depend on the numerical libraries in the third decimal. `requirements-experiments.txt`
in the repository root pins the environment used for the checks below (Python 3.13, scikit-learn 1.8.0,
scipy 1.18.1, numpy 2.5.5).

* Embedding classifier, evaluations A and B: the binary rows of the paper are reproduced exactly with
  scikit-learn 1.5.2, 1.6.1, 1.7.2 and 1.8.0. With scikit-learn 1.9.1 evaluation A gives recall 0.962 and
  F1 0.899 where the paper reports 0.968 and 0.902.
* n-gram classifier: the binary row of evaluation A is reproduced exactly (recall 0.946, FPR 0.113,
  F1 0.896). In the pinned environment the four-level scores of evaluation A are QWK 0.824 and accuracy
  0.685 (paper: 0.826 and 0.689), and evaluation B gives recall 0.962, FPR 0.131, F1 0.893 (paper: 0.968,
  0.124, 0.900). The selected regularization constant is the largest of the grid and the solver stops at
  `max_iter=2000`, so the fit is sensitive to the library build. The library versions of the original run
  of 10 Dec 2026 were not recorded.
* No ranking and no conclusion of the paper changes with these differences.

## Strict number rule (exploratory, 16 Dec 2026)

`python baselines/number_baseline.py --strict` counts only standalone numbers and ignores the digits that
Arabizi uses as letters. On the 460 gold prompts it reaches recall 0.946, FPR 0.142 and F1 0.878, against
F1 0.779 for the rule reported in the paper. The paired F1 difference between the n-gram classifier of
evaluation A and this rule is +0.018 with a 95% interval from -0.007 to +0.044, which includes zero. This
check was made after the paper was submitted and is not part of its protocol.

