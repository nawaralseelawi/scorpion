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

## Tests

```bat
python -m pytest -q baselines\tests
```
