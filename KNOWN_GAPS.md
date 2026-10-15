# Known gaps

Status of the gaps recorded against v0.5.0 (verified 13 Oct 2026) after the 0.5.1 fixes
(Mustafa S. Aljumaily, 15 Oct 2026; reviewed and re-run by Nawar S. Alseelawi).

| # | Gap in 0.5.0 | Status in 0.5.1 | Reproduce / verify |
|---|--------------|-----------------|--------------------|
| 1 | The phrase "top secret" / "سري للغاية" in ordinary text triggered `block_alert` | resolved: a multi-word marking is a stamp only when it stands alone on its line, opens the first line, or follows a label such as "التصنيف:" / "Classification:"; self-declaring sentences ("this document is confidential") are listed under `markings_anywhere` and still match in running text | `Scorpion().inspect("What does the phrase top secret mean in a government context?").action == "allow"`; `Scorpion().inspect("سري للغاية\nجدول الحراسة", destination="local").action == "block_alert"` |
| 2 | Rules compared level by equality only | `min_level` resolved: ordered comparison on the policy's level list; a rule with both `level` and `min_level` is rejected at load time. `min_confidence` **open**, see below | `when: {min_level: confidential}` matches `confidential` and `top_secret` |
| 3 | `sting_top_secret` said the security team "was notified" | resolved: wording copied from `oil_generic_v1.yaml` ("recorded for review") | `grep -rn notified policies/` returns nothing |
| 4 | Log carried `text_sha256_16`, an unkeyed truncated SHA-256 | resolved: `text_hmac_16` = HMAC-SHA256 under `SCORPION_LOG_HMAC_KEY`; a random per-process key with one warning when the variable is unset; the key is never logged or returned | `Scorpion().inspect("x").to_log()` has `text_hmac_16` and no `text_sha256_16` |
| 5 | `restore()` silently left `[ EMAIL_1 ]`, `[email_1]`, `EMAIL_1` in the reply | resolved: `restore_checked()` accepts the three forms in one pass and returns `RestoreResult(text, unresolved)`; `restore()` keeps its old signature | `Scorpion.restore_checked("[ EMAIL_1 ]", {"[EMAIL_1]": "a@b.c"})` |
| 6 | Phone without the leading zero was not detected | resolved: prefix optional, digit guards kept | `Scorpion().inspect("7701234567")` finds a phone; `"1234567890"` and `"77012345678"` do not |
| 7 | `csv.field_size_limit(sys.maxsize)` raised `OverflowError` on Windows (test `test_import_csv_maps_labels_strips_stamps_and_caps`) | resolved in 0.5.1 review: `_raise_csv_field_limit()` backs off until the interpreter accepts the value | `python -m pytest -q tests/test_data_tools.py` on Windows |

Test count: 86 in 0.5.0, 121 in 0.5.1 (`python -m pytest -q`).

## `min_confidence` in rule conditions (open)

Not implemented. The confidence carried by a decision today (`Decision.classifier_info["confidence"]`)
is not a probability on every path:

- `GazetteerClassifier` returns a constant `confidence=1.0`, which is not a measurement.
- A classifier result returned as a bare level name takes the `ClassifierResult` default of `1.0`.
- `CompositeClassifier` forwards only the winning member's confidence.
- When the level comes from an explicit marking or a data-type floor there is no confidence at all.

Implementing the key now would mean inventing a confidence for these cases. The item stays open until
a calibrated probability from the linear or embedding classifier is passed through to the decision,
with an explicit "absent" value on the other paths.

## Still open from the technical report (not scheduled for 0.5.x)

- No Arabizi handling; no entropy-based secret detector.
- Hex, URL-encoding, spelled-out digits and reversed strings pass the detectors.
- Shadow mode is all-or-nothing across the composite classifier.
- No session-level aggregation.

Real-data files (`data/unlabeled*.jsonl`, manifests, `doc_labels.csv`, `data/real_labeled.jsonl`) and the
embedding cache are excluded from the repository on purpose; see `.gitignore`.
