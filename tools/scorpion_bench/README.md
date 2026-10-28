# Scorpion benchmark generator (`bench/`)

Generates the Arabic–English sensitivity-level benchmark for the policy `oil_generic_v1`
(revision 1.1): 12 topics × the levels each topic admits (46 cells) × 5 language modes
(MSA, Iraqi, English, mixed, Arabizi) = 230 cells, 20 prompts per cell by default = 4,600 prompts.
Every topic appears at every level the policy admits, so topic cannot stand in for level; the
run ends with a `diagnostics.json` that measures exactly that (TopicLeak), plus language leak,
model leak, template leak and duplicates.

Inputs (all in this folder, all fictional or public):

| File | Role |
|------|------|
| `oil_generic_v1.yaml` | Reference policy, revision 1.1: level definitions, topic × level matrix, tie-break rules |
| `lexicon.fictional.yaml` | Invented fields, wells, projects, facilities, organizations, contractors, systems, identifier patterns, person names |
| `csv_harvest_domains_doctypes.json` | Document-type slot lists per domain (harvested from the earlier question bank) |

Outputs (in `--out`):

| File | Content | Who sees it |
|------|---------|-------------|
| `benchmark_unlabeled.jsonl` | `id, text, policy_id, lang_mode, group` | annotators (the labelling tool reads `id`, `text`, `group`) |
| `benchmark_generator_labels.jsonl` | `id, topic, level, lang_mode, model, cell_id, source_text, seed, text` | never the annotators |
| `generation_log.jsonl` | one line per API call: tokens, counts, attempt (no prompt text) | — |
| `diagnostics.json` | TopicLeak and the other diagnostics | the paper |

## Requirements

Python 3.10+ and `pyyaml` (pure-Python fallback works when compiled extensions are blocked).
No SDKs: the providers are called with the standard library.

```
pip install pyyaml pytest
python -m pytest -q tests          # 9 tests, no network
```

## Keys

Keys are read from environment variables at call time and never written anywhere:

```
ANTHROPIC_API_KEY    for  anthropic:<model id>     e.g. anthropic:claude-sonnet-5-5
OPENROUTER_API_KEY   for  openrouter:<model id>    e.g. openrouter:<id from --list-openrouter-models>
```

## Running (Windows PowerShell, from this folder)

```
# 0. Everything works without a key? (mock provider, 230 cells, writes out_dry/)
python -m bench.generate --dry-run --out out_dry --per-cell 4

# 1. Which OpenRouter models are available to this key, with prices
python -m bench.generate --list-openrouter-models | findstr /i "qwen gpt gemini"

# 2. Pilot: the first 5 cells, one model, 20 prompts per cell. Read the texts before going further.
python -m bench.generate --models anthropic:claude-sonnet-5-5 --limit-cells 5 --out out_pilot

# 3. Probe every model once (tiny request), then the full run with three model families
#    (each cell's 20 prompts are split 7/7/6 across them)
python -m bench.generate --probe --models anthropic:claude-sonnet-5-5,openrouter:openai/gpt-6-luna,openrouter:qwen/qwen3.7-plus
python -m bench.generate --models anthropic:claude-sonnet-5-5,openrouter:openai/gpt-6-luna,openrouter:qwen/qwen3.7-plus --out out_full
```

The run is resumable: interrupt it and run the same command again; complete cells are skipped.
`diagnostics.json` reports the tokens used per model so the cost can be read off the provider's
price list instead of estimated.

## Design notes

- **Blind labels.** The annotators' file has no level, no cell and no model. The generator label is
  kept in a separate file and is compared with the human labels only after annotation.
- **No stamps.** The prompts never contain classification words (سري, confidential, top secret, …);
  a row that does is rejected. Stamp handling is the engine's marking rule and is tested separately.
- **Model diversity.** Each cell's quota is split evenly across the listed models, so a model's style
  is never confounded with a cell. `model_leak` in the diagnostics confirms that model does not
  predict level.
- **Arabizi.** Generated as Iraqi Arabic, then transliterated by rules (`bench/arabizi.py`) with a
  seeded choice among the common conventions (ح→7, ع→3, خ→5/kh, ق→q/8/g, …). The Arabic source is
  kept in `source_text` for the manual clean-up pass; the seed is recorded, so the pass is reproducible.
- **Empty cells.** `hse_incidents/top_secret` and `hr_personnel/top_secret` are `null` in the policy
  (expert decision, 14 Oct 2026) and produce no rows. The structural TopicLeak floor this leaves is
  0.0250 (`validate_policy.py` in the engine repository); the generated corpus reproduces it.
- **Rejections.** A returned prompt is dropped when it contains a stamp word, duplicates an earlier
  prompt, has fewer than four words, or is in the wrong script for its mode. The generator over-asks
  on retries to fill the quota; a cell that stays short is reported in the log.

## Files

```
scorpion_bench/
├── README.md
├── oil_generic_v1.yaml
├── lexicon.fictional.yaml
├── csv_harvest_domains_doctypes.json
├── bench/
│   ├── __init__.py
│   ├── generate.py        # plan, prompts, parsing, writing, resume, CLI
│   ├── providers.py       # anthropic / openrouter / mock, stdlib only
│   ├── arabizi.py         # rule-based transliteration
│   └── topicleak.py       # TopicLeak, language/model leak, template leak, duplicates
└── tests/
    └── test_bench.py
```
