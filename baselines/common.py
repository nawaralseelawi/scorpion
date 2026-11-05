"""Shared plumbing for the baseline runners.

Every runner reads the unlabeled benchmark (id, text, lang_mode, group), applies one system to each text
and appends one JSON line per text to a predictions file. Runs are resumable: ids already present in the
output are skipped, so a crashed or interrupted run continues where it stopped.

Prediction line (no prompt text is ever written):
  {"id", "system", "intervene": bool|null, "level": str|null, "action": str|null,
   "detail": {...system-specific, no text...}, "latency_ms": float, "error": str|null}

A metadata file <output>.meta.json records versions, host, command line and timing of the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

REPO = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO / "benchmark" / "v1" / "benchmark_unlabeled.jsonl"
DEFAULT_IDS_920 = REPO / "benchmark" / "v1" / "annotation_ids.txt"
LEVELS = ["public", "internal", "confidential", "top_secret"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_rows(path: Path, ids_file: Optional[Path] = None, limit: Optional[int] = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if ids_file is not None:
        wanted = {line.strip() for line in ids_file.read_text(encoding="utf-8").splitlines() if line.strip()}
        rows = [r for r in rows if r["id"] in wanted]
        missing = wanted - {r["id"] for r in rows}
        if missing:
            raise SystemExit(f"{len(missing)} ids from {ids_file.name} are not in {path.name}")
    if limit:
        rows = rows[:limit]
    return rows


def done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut by a crash; the id is simply run again
        if rec.get("error") is None:
            done.add(rec["id"])
    return done


def package_versions(names: Iterable[str]) -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {}
    for name in names:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_commit() -> Optional[str]:
    try:
        res = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return res.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def host_info() -> dict[str, Any]:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count()}


def base_parser(description: str, default_output: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="unlabeled benchmark JSONL")
    ap.add_argument("--output", type=Path, default=Path(default_output), help="predictions JSONL (appended)")
    ap.add_argument("--ids", type=Path, default=None,
                    help="optional file with one id per line; e.g. benchmark/v1/annotation_ids.txt for the 920-row sample")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (pilot runs)")
    return ap


def run(system: str, rows: list[dict], predict: Callable[[str], dict[str, Any]], out_path: Path,
        meta: dict[str, Any], input_path: Path, progress_every: int = 100) -> dict[str, Any]:
    """Apply `predict` to every row not yet in `out_path`; write predictions and the metadata file.

    `predict(text)` returns a dict with any of: intervene, level, action, detail. Exceptions are recorded
    by type name only (an exception message may quote the input), and the row is retried on the next run."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out_path)
    todo = [r for r in rows if r["id"] not in skip]
    print(f"[{system}] {len(rows)} rows selected, {len(skip & {r['id'] for r in rows})} already done, {len(todo)} to run",
          flush=True)
    started = time.time()
    errors = 0
    latencies: list[float] = []
    with open(out_path, "a", encoding="utf-8") as fh:
        for i, row in enumerate(todo, 1):
            t0 = time.perf_counter()
            try:
                res = predict(row["text"])
                err = None
            except Exception as exc:  # recorded and retried on the next run
                res, err = {}, type(exc).__name__
                errors += 1
            ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(ms)
            rec = {"id": row["id"], "system": system, "intervene": res.get("intervene"), "level": res.get("level"),
                   "action": res.get("action"), "detail": res.get("detail", {}), "latency_ms": round(ms, 3),
                   "error": err}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % progress_every == 0 or i == len(todo):
                rate = i / max(time.time() - started, 1e-9)
                eta_min = (len(todo) - i) / rate / 60 if rate else 0.0
                print(f"[{system}] {i}/{len(todo)}  errors={errors}  {rate:.2f} rows/s  eta {eta_min:.1f} min", flush=True)
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    previous = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    sessions = previous.get("sessions", [])
    sessions.append({"started_unix": round(started, 1), "seconds": round(time.time() - started, 1), "rows_run": len(todo),
                     "errors": errors, "argv": sys.argv[1:]})
    full_meta = {"system": system, "input": str(input_path.name), "input_sha256": sha256_file(input_path),
                 "git_commit": git_commit(), "host": host_info(), **meta, "sessions": sessions}
    meta_path.write_text(json.dumps(full_meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"rows_run": len(todo), "errors": errors}
