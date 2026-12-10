# Scorpion benchmark v1 (policy `oil_generic_v1`, revision 1.1)

4,600 employee-to-assistant prompts for a **fictional** oil company, labelled by sensitivity level
under the written policy `oil_generic_v1.yaml`: 12 topics x the levels the policy admits
(46 cells) x 5 language modes (MSA, Iraqi Arabic, English, Arabic-English mixed, Arabizi) x 20.
Every name, identifier, figure and system in the data is invented (`tools/scorpion_bench/lexicon.fictional.yaml`).

| File | Content | Audience |
|------|---------|----------|
| `benchmark_unlabeled.jsonl` | `id, text, policy_id, lang_mode, group` | annotators, baselines |
| `benchmark_generator_labels.jsonl` | `id, topic, level, lang_mode, model, cell_id, source_text, seed, text` | researchers; generator labels, not ground truth |
| `diagnostics.json` | TopicLeak, language/model/frame/length leak, publication-cue balance, counts | the paper |
| `annotation_manifest.json` | seed, counts and SHA-256 of the frozen files and of the 920-row sample of the first (external) round | the paper |
| `expert_ids.txt` | ids of the 460-row expert sample | the paper |
| `policy_review_selection.json` | the 53 adjudicated rows reviewed against the policy, with the cited cell | the paper |

Generated 24-29 Oct 2026 with `tools/scorpion_bench` (see its README for the exact commands) by three
model families, each cell's quota split across them: `anthropic:claude-sonnet-5-5`,
`openrouter:openai/gpt-6-luna`, `openrouter:qwen/qwen3.7-plus`. Claude Sonnet 5.5 declined 42 prompts in
seven top_secret cells (control-system vulnerabilities, intrusion paths, sabotage-enabling failure points);
those rows come from the other two models.

Diagnostics of this release (`python -m bench.generate --diagnostics-only --out out_full`):
TopicLeak 0.0250 (the structural floor of the 46-cell matrix), language leak 0.0, model leak 0.0005,
frame leak 0.0022, length leak 0.0803, duplicate rate 0.0.

Frozen: SHA-256 of `benchmark_generator_labels.jsonl` is
`646cc8360ed33c41351601902bfdc9b07276fb585c10a3f181a34d0afaf73e62`. Any change is a new version.

## Human labels

A first round with two external annotators on a 920-row sample (`annotation_ids.txt`) did not reach the
agreement gate (Cohen's kappa 0.251 on the 85 rows both labelled, gate 0.6); its labels are not used as
ground truth and are not released.

The reference labels come from an expert round by the two authors on a 460-row sample
(`expert_ids.txt`: 2 rows per language-mode cell, 230 cells, seed 11): independent blind labelling
(before discussion: four-level kappa 0.403, binary kappa 0.721 for public+internal vs
confidential+top_secret), adjudication of the 204 disagreements by discussion, then a review of 53
adjudicated rows whose label differed from an explicit cell or rule of the policy
(`policy_review_selection.json`). The binary decision is the primary measure; the four levels are
secondary. Label files in `expert/`:

| File | Content |
|---|---|
| `expert_labels_rev2.jsonl` | the gold reference: id, level, level_rev1, both experts' labels (E1, E2), source (agreed / adjudicated / policy_review) |
| `expert_labels_rev1.jsonl` | the labels as adjudicated, before the policy review; reported beside rev2 |
| `adjudication.jsonl` | the 204 disagreements with both labels and the decided label |
| `policy_review.jsonl` | the 53 reviewed rows: decided label, cited policy level, final label |

`python baselines/make_gold.py` joins the gold labels with language mode, topic and text for the scorer.
Scripts: `tools/scorpion_bench/bench/expert_agreement.py`, `expert_final.py`, `expert_rev2.py`.
