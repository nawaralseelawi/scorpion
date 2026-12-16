"""Number-presence baseline (Genome decision of 10 Dec 2026).

One rule, no training and no labels: a text is flagged as sensitive when it contains at least one number
token after the engine's normalisation (Arabic-Indic digits are folded to ASCII and digit runs are masked).
In benchmark v1 the share of texts with a number rises from about a quarter of the public texts to more than
nine in ten of the confidential and top-secret ones, so any system reported in the paper is shown next to
this row, as it is next to the length baseline. The rule makes a binary decision only: `level` is null.

  python baselines/number_baseline.py --output results/preds_number_rule.jsonl

Strict variant (exploratory, added 16 Dec 2026, after the paper was submitted). Arabizi writes several Arabic
letters with digits (3, 7, 2, 5, 9), so the rule above flags every Arabizi text whatever its level. The strict
variant counts only standalone numbers: a digit run, with inner separators, that is not attached to a Latin
letter or to another digit run on either side. Digits used as letters inside Arabizi words are ignored, and
so are tokens such as "10km" or "BU14"; "SRH-12" still counts through the "12" after the hyphen.

  python baselines/number_baseline.py --strict --output results/preds_number_rule_strict.jsonl
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import base_parser, load_rows, package_versions, run  # noqa: E402
from scorpion.classifier.features import tokens  # noqa: E402

MIN_NUMBERS = 1


def count_numbers(text: str) -> int:
    """Tokens that contain a digit; `tokens` has already replaced every digit run by "0"."""
    return sum(1 for tok in tokens(text) if "0" in tok)


_FOLD_DIGITS = str.maketrans("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
                             "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9",
                             "01234567890123456789")
_STANDALONE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,:/\-]\d+)*%?(?![A-Za-z0-9])")


def count_standalone_numbers(text: str) -> int:
    """Digit runs not attached to a Latin letter, after folding Arabic-Indic digits to ASCII."""
    return len(_STANDALONE.findall(text.translate(_FOLD_DIGITS)))


def predict(text: str) -> dict:
    n = count_numbers(text)
    return {"intervene": n >= MIN_NUMBERS, "level": None, "action": None, "detail": {"n_numbers": n}}


def predict_strict(text: str) -> dict:
    n = count_standalone_numbers(text)
    return {"intervene": n >= MIN_NUMBERS, "level": None, "action": None, "detail": {"n_numbers": n}}


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(__doc__, "results/preds_number_rule.jsonl")
    ap.add_argument("--strict", action="store_true",
                    help="count only standalone numbers (digits inside Latin-letter words are ignored)")
    args = ap.parse_args(argv)
    rows = load_rows(args.input, args.ids, args.limit or None)
    versions = package_versions(["scorpion-dlp", "numpy"])
    if args.strict:
        meta = {"rule": f"at least {MIN_NUMBERS} standalone number", "versions": versions}
        run("number_rule_strict", rows, predict_strict, args.output, meta, args.input)
    else:
        meta = {"rule": f"at least {MIN_NUMBERS} number token", "versions": versions}
        run("number_rule", rows, predict, args.output, meta, args.input)
    return 0


if __name__ == "__main__":
    sys.exit(main())
