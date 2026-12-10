"""Number-presence baseline (Genome decision of 10 Dec 2026).

One rule, no training and no labels: a text is flagged as sensitive when it contains at least one number
token after the engine's normalisation (Arabic-Indic digits are folded to ASCII and digit runs are masked).
In benchmark v1 the share of texts with a number rises from about a quarter of the public texts to more than
nine in ten of the confidential and top-secret ones, so any system reported in the paper is shown next to
this row, as it is next to the length baseline. The rule makes a binary decision only: `level` is null.

  python baselines/number_baseline.py --output results/preds_number_rule.jsonl
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import base_parser, load_rows, package_versions, run  # noqa: E402
from scorpion.classifier.features import tokens  # noqa: E402

MIN_NUMBERS = 1


def count_numbers(text: str) -> int:
    """Tokens that contain a digit; `tokens` has already replaced every digit run by "0"."""
    return sum(1 for tok in tokens(text) if "0" in tok)


def predict(text: str) -> dict:
    n = count_numbers(text)
    return {"intervene": n >= MIN_NUMBERS, "level": None, "action": None, "detail": {"n_numbers": n}}


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(__doc__, "results/preds_number_rule.jsonl")
    args = ap.parse_args(argv)
    rows = load_rows(args.input, args.ids, args.limit or None)
    meta = {"rule": f"at least {MIN_NUMBERS} number token", "versions": package_versions(["scorpion-dlp", "numpy"])}
    run("number_rule", rows, predict, args.output, meta, args.input)
    return 0


if __name__ == "__main__":
    sys.exit(main())
