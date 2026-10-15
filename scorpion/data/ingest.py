"""Turn folders of documents (or an already-labeled CSV) into JSONL rows for labeling / training.

Row schema: {"id", "text", "group", ["level", "annotator", "order"]}
`group` = the source document. All chunks of one document MUST share a group so train/test splits and the
bootstrap never put pieces of the same document on both sides (that would inflate every number).
"""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from ..synth import LEVELS, WRAPPERS

# ------------------------------------------------------------------ marking stripping
# Real classified documents carry their own stamps ("CONFIDENTIAL", "سري للغاية", portion marks like "(C)").
# The explicit-marking rule already handles stamps. If they stay in the text, the semantic classifier just learns
# to read the stamp and its score says nothing about content understanding. Strip them for semantic training/eval.
_MARK_WORDS = re.compile(
    r"\b(?:unclassified|confidential|secret|top\s+secret|noforn|sipdis|sbu|for\s+official\s+use\s+only|"
    r"limited\s+official\s+use|classified\s+by|derived\s+from|declassify\s+on|reason:)\b|سري\s+للغاية|سري\s+جدا|\bسري\b|\bسرية\b",
    re.IGNORECASE,
)
_SPACED = re.compile(r"(?:\b[A-Za-z]\s){6,}[A-Za-z]\b")            # "C O N F I D E N T I A L"
_PORTION = re.compile(r"\((?:U|C|S|TS|SBU|S/NF|C/NF|U/FOUO|FOUO)\)")  # paragraph portion markings
_SHORT_LINE = 80


def strip_markings(text: str) -> str:
    """Best-effort removal of classification stamps. Always spot-check the output on your real data."""
    out = []
    for line in text.splitlines():
        if _SPACED.search(line) and len(line.strip()) <= 120:
            continue                                                   # spaced-out stamp, possibly with a header tail
        if len(line.strip()) <= _SHORT_LINE and _MARK_WORDS.search(line):
            continue                                                   # a short line with a marking word is a stamp
        if re.match(r"\s*classified\s+by\b", line, re.IGNORECASE):
            continue
        out.append(_PORTION.sub("", line))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# ------------------------------------------------------------------ chunking
def _hard_split(piece: str, max_chars: int) -> list[str]:
    """Last resort for a block with no sentence punctuation (e.g. a long table row): cut at whitespace."""
    out = []
    while len(piece) > max_chars:
        cut = piece.rfind(" ", 0, max_chars)
        cut = cut if cut > max_chars // 2 else max_chars
        out.append(piece[:cut].strip())
        piece = piece[cut:].strip()
    if piece:
        out.append(piece)
    return out


def chunk_text(text: str, min_chars: int = 200, max_chars: int = 1200) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for p in paras:
        if len(p) > max_chars:  # split a long paragraph at sentence boundaries
            if cur:
                chunks.append(cur)
                cur = ""
            buf = ""
            sentences = [x for s_ in re.split(r"(?<=[.!?؟])\s+", p) for x in _hard_split(s_, max_chars)]
            for s in sentences:
                if buf and len(buf) + len(s) + 1 > max_chars:
                    chunks.append(buf.strip())
                    buf = ""
                buf += (" " if buf else "") + s
            if buf:
                chunks.append(buf.strip())
            continue
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur)
            cur = ""
        cur += ("\n\n" if cur else "") + p
    if cur:
        chunks.append(cur)
    merged: list[str] = []
    for c in chunks:  # fold tiny chunks into their neighbour
        if merged and len(c) < min_chars and len(merged[-1]) + len(c) + 2 <= max_chars:
            merged[-1] += "\n\n" + c
        else:
            merged.append(c)
    return [c for c in merged if len(c) >= 40]


def _docx_text(path: Path) -> tuple[str, dict]:
    """Extract a .docx in DOCUMENT ORDER: paragraphs and tables. Each table row becomes its own block
    ("cell | cell | cell", merged cells de-duplicated), so the chunker packs whole rows. Many institutional documents
    are mostly tables; reading only `doc.paragraphs` silently drops most of their text.
    Not extracted: headers/footers, text boxes, footnotes, and tables nested inside table cells (counted in the stats)."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    parts: list[str] = []
    stats = {"paragraphs": 0, "tables": 0, "table_rows": 0, "nested_tables_skipped": 0}
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            t = Paragraph(child, d).text.strip()
            if t:
                parts.append(t)
                stats["paragraphs"] += 1
        elif tag == "tbl":
            stats["tables"] += 1
            for row in Table(child, d).rows:
                seen, cells = [], []
                for c in row.cells:
                    if any(c._tc is s_ for s_ in seen):  # a merged cell is repeated once per grid column
                        continue
                    seen.append(c._tc)
                    stats["nested_tables_skipped"] += len(c.tables)
                    txt = " ".join(c.text.split())
                    if txt:
                        cells.append(txt)
                if cells:
                    parts.append(" | ".join(cells))
                    stats["table_rows"] += 1
    return "\n\n".join(parts), stats


def _read(path: Path) -> tuple[str, dict | None] | None:
    suf = path.suffix.lower()
    if suf in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="replace"), None
    if suf == ".docx":
        try:
            return _docx_text(path)
        except ImportError:
            print(f"skip {path.name}: pip install python-docx", file=sys.stderr)
            return None
    if suf == ".pdf":
        try:
            import pypdf
        except ImportError:
            print(f"skip {path.name}: pip install pypdf", file=sys.stderr)
            return None
        return "\n\n".join((pg.extract_text() or "") for pg in pypdf.PdfReader(str(path)).pages), None
    return None


def _is_arabic(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("\u0600" <= c <= "\u06ff" for c in letters) / len(letters) > 0.5


def _wrap(text: str, rng: random.Random) -> str:
    """Put a neutral instruction around the chunk, like a real prompt ("summarize this: ...")."""
    return rng.choice(WRAPPERS["ar" if _is_arabic(text) else "en"]).format(c=text)


def _row_id(group: str, idx: int, text: str) -> str:
    return hashlib.sha1(f"{group}:{idx}:{text[:80]}".encode("utf-8")).hexdigest()[:12]


def ingest_folder(root: str | Path, out: str | Path, wrap: bool = False, strip: bool = False, seed: int = 7,
                  min_chars: int = 200, max_chars: int = 1200, include: list[str] | None = None,
                  max_per_file: int | None = None) -> int:
    """Folder -> JSONL chunks (+ `<out>.manifest.json` with per-file counts, no content).
    With strip=True, stamps are removed from `text` (what the model trains on); when a chunk changed, the original is
    kept in `display_text` so a human annotator still sees the stamp that tells them the document's real level.
    include: only files whose relative path matches one of these fnmatch patterns (e.g. ["*دليل*", "a.docx"]).
    max_per_file: keep at most N chunks per document (random but reproducible), so one huge document cannot dominate
    the labeling pool or the evaluation."""
    root, rng, n = Path(root), random.Random(seed), 0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"tool": "scorpion.data.ingest", "settings": {"strip": strip, "wrap": wrap, "min_chars": min_chars,
                      "max_chars": max_chars, "seed": seed}, "files": {}}
    with open(out, "w", encoding="utf-8") as fh:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(root).as_posix()
            if include and not any(fnmatch.fnmatch(rel, pat) for pat in include):
                continue
            got = _read(path)
            if got is None:
                continue
            raw, doc_stats = got
            group = path.relative_to(root).as_posix()
            info = {"chars": len(raw), "chunks": 0, "stripped_chunks": 0, **({"docx": doc_stats} if doc_stats else {})}
            chunks = list(enumerate(chunk_text(raw, min_chars, max_chars)))
            info["chunks_available"] = len(chunks)
            if max_per_file and len(chunks) > max_per_file:
                chunks = sorted(random.Random(f"{seed}:{group}").sample(chunks, max_per_file))
            for i, chunk in chunks:
                row = {"id": _row_id(group, i, chunk), "group": group}
                text = strip_markings(chunk) if strip else chunk
                if len(text) < 40:
                    continue
                if text != chunk:
                    row["display_text"] = chunk
                    info["stripped_chunks"] += 1
                row["text"] = _wrap(text, rng) if wrap else text
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                info["chunks"] += 1
                n += 1
            manifest["files"][group] = info
    manifest["total_chunks"] = n
    Path(str(out) + ".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return n


def parse_mapping(spec: str) -> dict[str, str]:
    """'UNCLASSIFIED=public,CONFIDENTIAL=confidential,SECRET=top_secret' -> dict (keys upper-cased)."""
    out = {}
    for pair in spec.split(","):
        k, _, v = pair.partition("=")
        if v.strip() not in LEVELS:
            raise ValueError(f"mapping value {v!r} must be one of {LEVELS}")
        out[k.strip().upper()] = v.strip()
    return out


def _raise_csv_field_limit() -> int:
    """Lift the csv module's 128 KB field limit so long document bodies are not rejected.

    `csv.field_size_limit(sys.maxsize)` raises OverflowError on Windows, where the limit is a C long
    (32-bit) even on 64-bit Python. Halve the request until the interpreter accepts it."""
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return limit
        except OverflowError:
            limit //= 2


def import_csv(path: str | Path, out: str | Path, text_col: str, label_col: str, mapping: dict[str, str],
               group_col: str | None = None, strip: bool = True, per_class: int | None = None, seed: int = 7,
               max_chars: int = 1500, min_chars: int = 80) -> dict[str, int]:
    """Import an ALREADY-LABELED CSV (e.g. a public dataset that carries official classification labels), mapping its
    labels to Scorpion levels. Texts are truncated to `max_chars`; `per_class` caps rows per level (random sample)."""
    _raise_csv_field_limit()
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = {l: [] for l in LEVELS}
    skipped_unmapped = skipped_short = 0
    with open(path, encoding="utf-8", newline="") as fh:
        for i, rec in enumerate(csv.DictReader(fh)):
            level = mapping.get(str(rec.get(label_col, "")).strip().upper())
            if level is None:
                skipped_unmapped += 1
                continue
            text = rec.get(text_col) or ""
            text = strip_markings(text) if strip else text
            text = text[:max_chars].strip()
            if len(text) < min_chars:
                skipped_short += 1
                continue
            group = str(rec[group_col]) if group_col else f"row-{i}"
            buckets[level].append({"id": _row_id(group, i, text), "text": text, "level": level, "group": group,
                                   "annotator": "source-label", "order": "random"})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(out, "w", encoding="utf-8") as fh:
        for level, rows in buckets.items():
            rng.shuffle(rows)
            rows = rows[:per_class] if per_class else rows
            counts[level] = len(rows)
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts["_skipped_unmapped"], counts["_skipped_short"] = skipped_unmapped, skipped_short
    return counts
