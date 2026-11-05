"""Scorpion engine (this repository) on the benchmark.

Decision for destination "cloud" with the reference policy. Without --classifier the engine runs its
detectors, markings and data-category floors only (rule configuration); with --classifier PREFIX it also
loads a trained linear classifier (PREFIX.npz + PREFIX.json) in enforce mode. The configuration is recorded. `intervene` is true when the request would not
leave unchanged: redact, reroute_local, block or block_alert. `warn` and `allow_logged` send the text as is.

  python baselines/run_scorpion.py --output results/preds_scorpion.jsonl
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import REPO, base_parser, load_rows, package_versions, run, sha256_file  # noqa: E402
from scorpion import Scorpion  # noqa: E402
from scorpion.policy import load_policy  # noqa: E402

INTERVENING = {"redact", "reroute_local", "block", "block_alert"}


def make_predict(policy_path: Path, destination: str, classifier: Path | None = None):
    engine = Scorpion(policy=load_policy(policy_path))
    if classifier is not None:
        from scorpion.classifier.linear import LinearSensitivityClassifier
        engine.classifier = LinearSensitivityClassifier.load(classifier)

    def predict(text: str) -> dict:
        d = engine.inspect(text, destination=destination)
        types = sorted({f.type for f in (d.findings or [])})
        return {"intervene": d.action in INTERVENING, "level": d.level, "action": d.action,
                "detail": {"finding_types": types, "n_findings": len(d.findings or [])}}

    return predict


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(__doc__, "results/preds_scorpion.jsonl")
    ap.add_argument("--policy", type=Path, default=REPO / "oil_generic_v1.yaml")
    ap.add_argument("--destination", default="cloud", choices=["cloud", "local", "external_tool"])
    ap.add_argument("--classifier", type=Path, default=None, help="linear classifier prefix (optional)")
    args = ap.parse_args(argv)
    rows = load_rows(args.input, args.ids, args.limit or None)
    meta = {"policy": args.policy.name, "policy_sha256": sha256_file(args.policy), "destination": args.destination,
            "classifier": None if args.classifier is None else {"prefix": args.classifier.name,
                "npz_sha256": sha256_file(args.classifier.with_suffix(".npz"))},
            "versions": package_versions(["scorpion-dlp", "pyyaml", "numpy"])}
    system = "scorpion" if args.classifier is None else f"scorpion+{args.classifier.name}"
    run(system, rows, make_predict(args.policy, args.destination, args.classifier), args.output, meta, args.input)
    return 0


if __name__ == "__main__":
    sys.exit(main())
