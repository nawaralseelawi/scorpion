"""LLM Guard 0.3.10 (Protect AI; repository archived 9 Jul 2026), input scanners, on the benchmark.

Scanners: Anonymize (default DeBERTa ai4privacy recognizer, language "en", threshold 0.5) and Secrets
(detect-secrets plugins), run with scan_prompt(..., fail_fast=False). This is the prompt-side data-leak
configuration the project documents for PII and credentials. `intervene` is true when any scanner marks
the prompt invalid. Validity and risk score per scanner are stored; the sanitized prompt is not.

The vault that Anonymize fills with original values is emptied after every prompt, so no value from one
prompt survives into the next and memory does not grow over the run. LLM Guard logging is set to ERROR.

Runs inside the pinned image (baselines/docker/llmguard.Dockerfile):
  docker run --rm -v "C:\\scorpion:/work" scorpion-llmguard python baselines/run_llmguard.py --output results/preds_llmguard.jsonl
(an absolute host path works in both cmd and PowerShell; %cd% is cmd-only)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import base_parser, load_rows, package_versions, run  # noqa: E402


def build_scanners():
    from llm_guard.input_scanners import Anonymize, Secrets
    from llm_guard.util import configure_logger
    from llm_guard.vault import Vault

    configure_logger(log_level="ERROR")
    vault = Vault()
    return [Anonymize(vault), Secrets()], vault


def make_predict(scanners=None, vault=None, scan_prompt=None):
    if scanners is None:
        scanners, vault = build_scanners()
    if scan_prompt is None:
        from llm_guard import scan_prompt

    def predict(text: str) -> dict:
        try:
            _sanitized, valid, scores = scan_prompt(scanners, text, fail_fast=False)
        finally:
            for item in list(vault.get()):
                vault.remove(item)
        detail = {name: {"valid": bool(valid[name]), "score": round(float(scores.get(name, 0.0)), 4)} for name in valid}
        return {"intervene": not all(valid.values()) if valid else False, "detail": {"scanners": detail}}

    return predict


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(__doc__, "results/preds_llmguard.jsonl")
    args = ap.parse_args(argv)
    rows = load_rows(args.input, args.ids, args.limit or None)
    meta = {"configuration": "input scanners Anonymize(vault) + Secrets(), defaults, fail_fast=False",
            "versions": package_versions(["llm-guard", "presidio-analyzer", "presidio-anonymizer", "transformers",
                                          "torch", "detect-secrets", "spacy", "en-core-web-sm"])}
    run("llmguard", rows, make_predict(), args.output, meta, args.input)
    return 0


if __name__ == "__main__":
    sys.exit(main())
