# Known gaps in v0.5.0 (verified 13 Oct 2026)

v0.5.0 adds data tooling only; detection, policy and classifier code are unchanged from v0.3.0.
Each item below was reproduced on this code and is scheduled for Phase 1, week 1.

| # | Gap | Reproduce |
|---|-----|-----------|
| 1 | The phrase "top secret" / "سري للغاية" in ordinary text triggers `block_alert` (both languages) | `Scorpion().inspect("What does the phrase top secret mean in a government context?")` |
| 2 | Rules compare level by equality only; no `min_level` / `min_confidence` | read `scorpion/policy.py` |
| 3 | `sting_top_secret` says the security team was notified; the engine only emits an action | `policies/default.yaml` |
| 4 | Log carries `text_sha256_16`, an unkeyed truncated SHA-256 | `Scorpion().inspect("...").to_log()` |
| 5 | `Scorpion.restore` silently returns the text unchanged for `[ EMAIL_1 ]`, `[email_1]`, `EMAIL_1` | call `restore` with those forms and the real `restore_map` |
| 6 | Phone written without the leading zero is not detected | `Scorpion().inspect("7701234567")` returns `allow`/`public` |

Also: real-data files (`data/unlabeled*.jsonl`, manifests, `doc_labels.csv`) are excluded from this archive on purpose.
