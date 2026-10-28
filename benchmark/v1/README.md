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
| `annotation_manifest.json` | seed, counts and SHA-256 of the frozen files and of the 920-row double-annotation sample | the paper |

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

The human-annotated subset (920 rows, two external annotators, quadratic-weighted kappa) is released
after the annotation round; the annotation sample itself and its key are withheld until then.
