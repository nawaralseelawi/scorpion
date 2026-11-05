"""Microsoft Presidio Analyzer, off-the-shelf, on the benchmark.

Configuration as shipped: AnalyzerEngine() with its default spaCy English pipeline (en_core_web_lg) and the
predefined recognizers, called with language="en". Presidio has no Arabic pipeline; the run measures what an
organization gets by installing it as documented (research question RQ2).

Every detected entity type and score is stored (never the matched text). `intervene` uses the score
threshold given by --threshold (default 0.5); the scorer can re-apply any other threshold or exclude
entity types afterwards.

  python baselines/run_presidio.py --output results/preds_presidio.jsonl
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import base_parser, load_rows, package_versions, run  # noqa: E402


def make_predict(threshold: float, analyzer=None):
    if analyzer is None:
        from presidio_analyzer import AnalyzerEngine
        analyzer = AnalyzerEngine()

    def predict(text: str) -> dict:
        results = analyzer.analyze(text=text, language="en")
        entities = sorted(({"type": r.entity_type, "score": round(float(r.score), 4)} for r in results),
                          key=lambda e: (-e["score"], e["type"]))
        return {"intervene": any(e["score"] >= threshold for e in entities),
                "detail": {"entities": entities, "max_score": entities[0]["score"] if entities else 0.0}}

    return predict


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(__doc__, "results/preds_presidio.jsonl")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args(argv)
    rows = load_rows(args.input, args.ids, args.limit or None)
    meta = {"configuration": "AnalyzerEngine() defaults, language=en", "threshold": args.threshold,
            "versions": package_versions(["presidio-analyzer", "spacy", "en-core-web-lg"])}
    run("presidio", rows, make_predict(args.threshold), args.output, meta, args.input)
    return 0


if __name__ == "__main__":
    sys.exit(main())
