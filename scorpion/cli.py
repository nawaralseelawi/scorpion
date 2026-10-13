"""Command line: `python -m scorpion inspect ...` and `python -m scorpion eval ...`."""
from __future__ import annotations

import argparse
import json
import sys

from .engine import Scorpion
from .policy import load_policy


def _engine(args) -> Scorpion:
    policy = load_policy(args.policy) if args.policy else None
    eng = Scorpion(policy, classifier_mode=args.classifier_mode)
    parts = []
    if args.lexicon:
        from .classifier import GazetteerClassifier
        parts.append(GazetteerClassifier.from_yaml(args.lexicon, eng.policy.levels))
    if args.classifier:
        from .classifier import LinearSensitivityClassifier
        parts.append(LinearSensitivityClassifier.load(args.classifier))
    if parts:
        from .classifier import CompositeClassifier
        eng.classifier = parts[0] if len(parts) == 1 else CompositeClassifier(parts, eng.policy.levels)
    return eng


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scorpion", description="Scorpion (العقرب) LLM DLP guardrail")
    ap.add_argument("--policy", help="path to a policy YAML (default: policies/default.yaml)")
    ap.add_argument("--classifier", help="model prefix, e.g. models/sensitivity_v0 (loads .npz + .json)")
    ap.add_argument("--lexicon", help="protected-terms YAML (see policies/lexicon.example.yaml)")
    ap.add_argument("--classifier-mode", default="enforce", choices=["enforce", "shadow"],
                    help="shadow: log the classifier's opinion without letting it change the decision")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("inspect", help="inspect one prompt (text argument or stdin)")
    p_in.add_argument("text", nargs="?", help="prompt text; reads stdin if omitted")
    p_in.add_argument("--dest", default="cloud", choices=["cloud", "local", "external_tool"])
    p_in.add_argument("--lang", default=None, choices=["ar", "en"])
    p_in.add_argument("--show-text", action="store_true", help="also print the text that would be forwarded")

    p_ev = sub.add_parser("eval", help="evaluate on a labeled JSONL file")
    p_ev.add_argument("path")
    p_ev.add_argument("-v", "--verbose", action="store_true", help="list every failing sample")

    args = ap.parse_args(argv)
    eng = _engine(args)

    if args.cmd == "inspect":
        text = args.text if args.text is not None else sys.stdin.read()
        d = eng.inspect(text, destination=args.dest, lang=args.lang)
        out = d.to_log()
        out["message"] = d.message
        if args.show_text:
            out["text_to_send"] = d.text_to_send(text)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    from .evaluate import run_eval
    return run_eval(eng, args.path, verbose=args.verbose)
