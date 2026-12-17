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
pip install -r requirements-experiments.txt
python baselines\classifier_experiment.py --features ngram --name ngram --tol 1e-8 --max-iter 100000 --out results
python baselines\classifier_experiment.py --features embedding --embeddings results\e5_small.npz --name e5small --tol 1e-8 --max-iter 100000 --out results
python baselines\classifier_report.py --labels GOLD_WITH_TEXT.jsonl --reference results\preds_judge_qwen2.5-7b.jsonl ^
    --reference results\preds_length_rev2.jsonl results\preds_clf_ngram_A.jsonl results\preds_clf_ngram_B.jsonl
```

`--tol 1e-8 --max-iter 100000` is the solver setting of the paper from draft 0.7 on (see "Solver tolerance"
below). Without these two options the script runs as it did on 10 Dec 2026 (tolerance 1e-4, 2000 iterations).
The n-gram run takes about 70 minutes on one core at this tolerance, the embedding run about 16.

`e5_small.npz` comes from `notebooks/e5_embeddings_benchmark_v1.ipynb` (Colab), which embeds the unlabeled
benchmark and reads no label. The prediction files are scored with `score_baselines.py` like any other system.

## Tests

```bat
python -m pytest -q baselines\tests
```

## Solver tolerance (17 Dec 2026)

The classifier numbers of arXiv v1 could not all be regenerated: a rerun gave a different third decimal in
several cells. The cause is the stopping rule of the solver, not the library version. At scikit-learn's
default tolerance (1e-4) L-BFGS stops before the optimum, and two runs need not stop at the same point.

* n-gram model of evaluation B (C = 32): 65 iterations at the default tolerance, against 235, 349 and 405
  at 1e-6, 1e-8 and 1e-10. The three tight fits make the same 460 decisions; the default-tolerance fit
  differs from them on 13.
* Embedding head of evaluation B (C = 8): 122 iterations against 344, 524 and 559; 6 decisions differ.
* The model saved on 10 Dec 2026 returned the n-gram evaluation-B row of arXiv v1 (0.968, 0.124, 0.900)
  and differed from the tight fit on 4 decisions, so that run and the rerun of 16 Dec stopped at
  different points.

From draft 0.7 on, the paper reports the fits at tolerance 1e-8 (`--tol 1e-8 --max-iter 100000`) in the
environment pinned by `requirements-experiments.txt` (Python 3.13, scikit-learn 1.8.0, scipy 1.18.1,
numpy 2.5.5). This is a deviation from the protocol of 10 Dec 2026 in a numerical setting only: features,
grids, nesting and thresholds are unchanged. Scores on the 460 gold prompts (rev2):

| System | Recall | FPR | F1 | QWK |
|:--|--:|--:|--:|--:|
| n-gram, evaluation A | 0.952 | 0.113 | 0.898 | 0.826 |
| E5-small, evaluation A | 0.968 | 0.120 | 0.902 | 0.784 |
| n-gram, evaluation B | 0.978 | 0.128 | 0.903 | 0.834 |
| E5-small, evaluation B | 0.978 | 0.128 | 0.903 | 0.789 |

`models/sensitivity_bench_v1` was refitted at this tolerance on 17 Dec 2026 and makes the same 460
decisions as evaluation B above. The script stops with an error if the solver reaches `--max-iter`
before the tolerance. No ranking and no conclusion of the paper changes between the two settings.

## Strict number rule (exploratory, 16 Dec 2026)

`python baselines/number_baseline.py --strict` counts only standalone numbers and ignores the digits that
Arabizi uses as letters. On the 460 gold prompts it reaches recall 0.946, FPR 0.142 and F1 0.878, against
F1 0.779 for the first number rule. The paired F1 difference between the n-gram classifier of evaluation A
(tolerance 1e-8) and this rule is +0.021 with a 95% interval from -0.005 to +0.046, and for the embedding
head +0.025 from -0.001 to +0.054; both include zero. The rule is +0.126 above the LLM judge (+0.068 to
+0.182). This check was made after arXiv v1 and is not part of the protocol; it is reported as exploratory
from draft 0.7 on.

