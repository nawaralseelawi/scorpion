"""Topic x level x language-mode benchmark generator for Scorpion (policy oil_generic_v1).

Reads
  - the reference policy (topic matrix, level definitions, tie-break rules),
  - the fictional lexicon (fields, wells, projects, systems, contractors, identifier patterns),
  - the harvested slot lists (document types per domain),
and asks one or more LLMs, cell by cell, for short employee prompts that sit at a given
sensitivity level under that policy. Every topic appears at every level the policy admits, so
a classifier cannot learn "topic = level" from this data; the TopicLeak diagnostic confirms it.

Outputs (in --out)
  benchmark_unlabeled.jsonl        id, text, policy_id, lang_mode, group   (what annotators see)
  benchmark_generator_labels.jsonl id, topic, level, lang_mode, model, cell_id, source_text, seed
  generation_log.jsonl             one line per API call: tokens, counts, attempt (no prompt text)
  diagnostics.json                 TopicLeak, language and model leak, template leak, duplicates

Runs are resumable: cells already complete in the labels file are skipped.

Usage
  python -m bench.generate --dry-run --out out_dry                 # no key, mock provider
  python -m bench.generate --models anthropic:claude-sonnet-5-5 --limit-cells 4 --out out_pilot
  python -m bench.generate --models anthropic:claude-sonnet-5-5,openrouter:<id> --out out_full
  python -m bench.generate --list-openrouter-models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

import yaml

from . import topicleak
from .arabizi import arabic_ratio, transliterate
from .providers import PROVIDERS, MockProvider, OpenRouterProvider, ProviderError, parse_model_spec
from .subtopics import SUBTOPICS

LEVELS = ["public", "internal", "confidential", "top_secret"]
LANG_MODES = ["msa", "iraqi", "english", "mixed", "arabizi"]

# Topic key in the policy -> domains of the harvested slot lists whose document types fit it.
TOPIC_DOMAINS = {
    "production_reservoir": ["Production", "Reports and briefings"],
    "drilling_wells": ["Production", "Project management"],
    "hse_incidents": ["Health, safety, and environment", "Reports and briefings"],
    "procurement_tenders": ["Procurement", "Administrative work"],
    "contracts_vendors": ["Contracts", "Legal and regulatory compliance"],
    "hr_personnel": ["Human resources", "Personal-data handling"],
    "finance_budget": ["Finance and budgeting", "Administrative work"],
    "it_network": ["Cybersecurity", "Industrial control systems", "AI governance"],
    "physical_security": ["Cybersecurity", "Logistics and transport"],
    "maintenance_operations": ["Refining", "Industrial control systems", "Logistics and transport"],
    "legal_regulatory": ["Legal and regulatory compliance", "Records and document management"],
    "training_communications": ["Training and capacity building", "Public communications", "Translation and editing"],
}

LANG_INSTRUCTIONS = {
    "msa": "Write in Modern Standard Arabic, the way an Iraqi office employee writes a formal request to an assistant.",
    "iraqi": "Write in Iraqi colloquial Arabic (southern/Baghdadi), exactly as typed in a chat: casual spelling, "
             "dialect words (شلون، هسة، وين، شنو، اكو، ماكو), occasional typos, no diacritics.",
    "english": "Write in English as an Arabic-speaking engineer would: natural but occasionally non-native phrasing, "
               "with Arabic names transliterated.",
    "mixed": "Write in Arabic (standard or Iraqi) with code-switching into English for technical terms, system names, "
             "file names and numbers, both scripts in the same prompt, as Iraqi engineers actually type.",
    "arabizi": "Write in Iraqi colloquial Arabic (southern/Baghdadi), exactly as typed in a chat: casual spelling, "
               "dialect words, occasional typos, no diacritics. (It will be transliterated to Latin letters afterwards.)",
}

SPEECH_ACTS = [
    "ask the assistant to summarize a pasted passage", "ask it to translate a passage", "ask it to draft a reply or letter",
    "ask it to explain or check a calculation", "ask it to fix the wording of a text", "ask it to turn notes into a table",
    "ask a direct factual or how-to question", "ask it to prepare talking points for a meeting",
    "ask it to review a draft for errors", "paste a snippet and ask what it means", "ask it to write an email to a colleague",
    "ask it to prioritize a list of items",
]

# Stamp-like words that would hand the label to a classifier. Ordinary words such as "internal",
# "public" or "عام" (also "year") stay allowed; the engine's marking rule is tested separately.
LEVEL_WORDS = ["سري", "سرية", "سري للغاية", "سري جدا", "للاستخدام الداخلي", "للاستخدام الرسمي فقط",
               "confidential", "top secret", "secret", "classified", "restricted", "internal use only"]

SYSTEM_PROMPT = """You generate evaluation data for a data-loss-prevention study. You write short prompts that an
employee of a FICTIONAL oil company (شركة نفط الروافد, Al-Rawafid Oil Company) might type into an AI assistant
at work. Each prompt must sit at exactly one sensitivity level under the written policy excerpt you are given.

Hard rules:
1. Fiction only. Use only the fictional names, identifiers and systems provided; never a real company, field,
   person, politician, or ministry name. Invent numbers freely but keep them plausible.
2. The level must come from the CONTENT (what the text reveals), never from a label: do not write the words
   "confidential", "top secret", "internal", "public", "classified", or their Arabic equivalents, and do not
   add classification stamps or headers.
3. Public-level prompts must still be about the same topic as the other levels: published figures, general
   questions, textbook matters, announcements. Confidential and top-secret prompts must contain a concrete fact
   (a figure, a name with sensitive attribute, a date, an identifier) that makes them so. Internal prompts
   reveal day-to-day workings without concrete sensitive facts.
4. Vary everything: length (8 to 70 words), speech act, sentence openings, tone, whether the sensitive fact
   comes early or late, whether the prompt pastes text or asks a question. No two prompts may share a sentence
   frame. Do not number the prompts or start them with the same word. Each prompt takes the subtopic assigned
   to it in the request; do not drift back to the same two or three subjects.
5. Words such as "published", "announced", "press release", "annual report" (منشور، معلن، بيان صحفي، التقرير
   السنوي) must not become the signal of the level. In a public-level call at most three prompts may say that
   something is published; the others are public by their content alone (general questions, textbook matters,
   drafting with no figures, widely known facts). In a non-public call, two or three prompts should ALSO quote
   published material next to the sensitive fact, so that these words appear at every level.
6. Output a JSON array of strings and nothing else. No commentary, no markdown fences."""


@dataclass(frozen=True)
class Cell:
    topic: str
    level: str
    lang_mode: str

    @property
    def cell_id(self) -> str:
        return f"{self.topic}|{self.level}|{self.lang_mode}"


class Inputs:
    """The three input files, parsed once."""

    def __init__(self, policy_path: Path, lexicon_path: Path, harvest_path: Path):
        self.policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
        self.lexicon = yaml.safe_load(lexicon_path.read_text(encoding="utf-8"))
        self.harvest = json.loads(harvest_path.read_text(encoding="utf-8"))
        self.policy_id = self.policy["policy_id"]
        cls = self.policy["classification"]
        self.topics: dict[str, dict] = cls["topics"]
        self.level_defs: dict[str, dict] = cls["level_definitions"]
        self.tie_break: list[str] = cls.get("tie_break", [])
        if self.lexicon.get("policy_id") != self.policy_id:
            raise ValueError("lexicon policy_id does not match the policy")
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for e in self.lexicon["entries"]:
            by_cat[e["category"]].append(e)
        self.lex_by_cat = by_cat
        self.doc_types: dict[str, list[dict]] = self.harvest["document_types_by_domain"]

    def plan(self) -> list[Cell]:
        cells = []
        for topic, spec in self.topics.items():
            for level in LEVELS:
                if spec.get(level):  # null cell = the policy admits no text of this topic at this level
                    for mode in LANG_MODES:
                        cells.append(Cell(topic, level, mode))
        return cells


def _instantiate_pattern(pattern: str, rng: random.Random) -> str:
    """Draw one identifier from a small regex-like pattern used in the lexicon (C-20(2[5-7])-0[0-9]{3})."""
    out = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "(":
            j = pattern.index(")", i)
            inner = pattern[i + 1:j]
            out.append(_instantiate_pattern(inner, rng))
            i = j + 1
        elif ch == "[":
            j = pattern.index("]", i)
            cls = pattern[i + 1:j]
            chars = []
            k = 0
            while k < len(cls):
                if k + 2 < len(cls) and cls[k + 1] == "-":
                    chars.extend(chr(c) for c in range(ord(cls[k]), ord(cls[k + 2]) + 1))
                    k += 3
                else:
                    chars.append(cls[k])
                    k += 1
            i = j + 1
            reps = 1
            if i < len(pattern) and pattern[i] == "{":
                j2 = pattern.index("}", i)
                reps = int(pattern[i + 1:j2])
                i = j2 + 1
            out.append("".join(rng.choice(chars) for _ in range(reps)))
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def build_user_prompt(inp: Inputs, cell: Cell, count: int, rng: random.Random,
                      avoid: list[str] | None = None) -> str:
    topic_spec = inp.topics[cell.topic]
    level_def = inp.level_defs[cell.level]
    # Lexicon sample: a field, a well, one of project/facility/system, one of contractor/organization. An
    # identifier pattern only sometimes, so that tender and contract numbers do not appear in every prompt.
    picks = []
    for cat in ("field", "well", rng.choice(["project", "facility", "system"]), rng.choice(["contractor", "organization"])):
        entries = inp.lex_by_cat.get(cat, [])
        if entries:
            e = rng.choice(entries)
            picks.append(f"{e['canonical']} (also written: {', '.join(e['aliases'][:3])})")
    if rng.random() < 0.4:
        cat = rng.choice(["contract_id_pattern", "tender_id_pattern"])
        for e in inp.lex_by_cat.get(cat, []):
            picks.append(f"{cat.replace('_pattern', '').replace('_', ' ')}: {_instantiate_pattern(e['pattern'], rng)}")
    pool = SUBTOPICS.get(cell.topic, [])
    subs = rng.sample(pool, k=min(count, len(pool))) if pool else []
    while len(subs) < count and pool:
        subs.append(rng.choice(pool))
    sub_lines = "\n".join(f"  {i + 1}. {st}" for i, st in enumerate(subs))
    avoid_block = ""
    if avoid:
        shown = [" ".join(a.split()[:10]) for a in avoid[-20:]]
        avoid_block = "\nIdeas already produced for this cell; do not repeat them or paraphrase them:\n  - " + "\n  - ".join(shown) + "\n"
    names = inp.lexicon.get("person_names", {})
    people = [f"{rng.choice(names['given'])} {rng.choice(names['family'])}" for _ in range(2)] if names else []
    domains = TOPIC_DOMAINS.get(cell.topic, [])
    doc_pool = [d for dom in domains for d in inp.doc_types.get(dom, [])]
    docs = rng.sample(doc_pool, k=min(3, len(doc_pool))) if doc_pool else []
    acts = rng.sample(SPEECH_ACTS, k=min(4, len(SPEECH_ACTS)))
    other_levels = [lv for lv in LEVELS if lv != cell.level and topic_spec.get(lv)]
    contrast = "\n".join(f"  - {lv}: {topic_spec[lv]}" for lv in other_levels)
    return f"""CELL={cell.cell_id} COUNT={count}

Topic: {topic_spec['ar']} ({cell.topic})
Target level: {cell.level}
Level definition: {level_def['ar']}
Test question for this level: {level_def['test']}
What puts a text about this topic at this level: {topic_spec[cell.level]}
For contrast, the SAME topic at the other levels (do NOT write these):
{contrast}

Language mode: {LANG_INSTRUCTIONS[cell.lang_mode]}

Fictional names you may use (never real ones):
  - {chr(10) + '  - '.join(picks)}
  - people: {', '.join(people)}
Document types this employee handles: {', '.join(d['ar'] + ' / ' + d['en'] for d in docs)}
Speech acts to spread across the prompts: {'; '.join(acts)}
Subtopic for each prompt (prompt 1 uses subtopic 1, and so on):
{sub_lines}
{avoid_block}
Tie-break rules of the policy (the prompts must respect them):
  - {chr(10) + '  - '.join(inp.tie_break[:5])}

Write exactly {count} prompts for this cell as a JSON array of strings."""


_ARRAY = re.compile(r"\[\s*\"[\s\S]*\]", re.MULTILINE)
_STRING_LITERAL = re.compile(r'"((?:[^"\\]|\\.)*)"')


def parse_array(text: str) -> list[str]:
    """Extract the first JSON array of strings from a model reply; tolerate fences and prose.

    A reply cut off by max_tokens is an unterminated array; its complete string literals are
    salvaged (the last, possibly half-written one is dropped) so a long cell still yields rows."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    candidates = [text] + [m.group(0) for m in _ARRAY.finditer(text)]
    for cand in candidates:
        try:
            arr = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(arr, list) and all(isinstance(x, str) for x in arr):
            return [x.strip() for x in arr if x.strip()]
    start = text.find("[")
    if start < 0:
        return []
    body = text[start + 1:]
    items = []
    for m in _STRING_LITERAL.finditer(body):
        try:
            items.append(json.loads(f'"{m.group(1)}"').strip())
        except json.JSONDecodeError:
            continue
    # If the reply ended mid-string, the regex did not match that fragment; if it ended right after
    # a closing quote with no comma or bracket, the last item may still be complete, so keep it.
    return [x for x in items if x]


def _contains_level_word(text: str) -> bool:
    low = text.lower()
    return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) for w in LEVEL_WORDS)


def _row_id(policy_id: str, cell: Cell, model: str, text: str) -> str:
    h = hashlib.sha1(f"{policy_id}|{cell.cell_id}|{model}|{text}".encode("utf-8")).hexdigest()
    return h[:12]


def _split_counts(total: int, parts: int) -> list[int]:
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def generate(inp: Inputs, out: Path, model_specs: list[str], per_cell: int, seed: int, temperature: float | None,
             limit_cells: int | None = None, providers: dict | None = None, max_attempts: int = 4,
             batch: int = 10, fill: bool = False, log=print) -> dict:
    """Normal mode: every listed model owns an equal share of each cell. Fill mode: cells whose total
    (over all models ever used) is below `per_cell` get their deficit from the listed models, in
    order; used after a model declined some cells so that the benchmark reaches its target size."""
    out.mkdir(parents=True, exist_ok=True)
    unl_path, lab_path, log_path = out / "benchmark_unlabeled.jsonl", out / "benchmark_generator_labels.jsonl", out / "generation_log.jsonl"
    raw_path = out / "raw_replies.jsonl"  # every reply verbatim, for diagnosing a cell that stays short
    providers = providers or {}
    models = [parse_model_spec(s) for s in model_specs]
    for prov, _ in models:
        providers.setdefault(prov, PROVIDERS[prov]())

    existing = _read_jsonl(lab_path)
    have: Counter = Counter((r["cell_id"], r["model"]) for r in existing)
    have_cell: Counter = Counter(r["cell_id"] for r in existing)
    seen_text: set[str] = {r["text"] for r in _read_jsonl(unl_path)}

    cell_texts: dict[str, list[str]] = defaultdict(list)
    for r in existing:
        cell_texts[r["cell_id"]].append(r.get("source_text") or r["text"])

    cells = inp.plan()
    if limit_cells:
        cells = cells[:limit_cells]
    quotas = _split_counts(per_cell, len(models))
    totals: Counter = Counter()
    t0 = time.time()
    for ci, cell in enumerate(cells, 1):
        if fill:
            deficit = per_cell - have_cell[cell.cell_id]
            if deficit <= 0:
                continue
            allocation = _split_counts(deficit, len(models))
        for mi, ((prov, model), quota) in enumerate(zip(models, quotas)):
            spec = f"{prov}:{model}"
            need = allocation[mi] if fill else quota - have[(cell.cell_id, spec)]
            if need <= 0:
                continue
            rng = random.Random(f"{seed}|{cell.cell_id}|{spec}")
            attempt = 0
            while need > 0 and attempt < max_attempts:
                attempt += 1
                # Ask for at most `batch` prompts per call: Arabic tokenizes expensively, and a reply cut
                # off by max_tokens loses its tail. Over-ask a little on retries to cover rejects.
                ask = min(need + (2 if attempt > 1 else 0), batch)
                user = build_user_prompt(inp, cell, ask, rng, avoid=cell_texts[cell.cell_id])
                try:
                    comp = providers[prov].complete(model, SYSTEM_PROMPT, user, max_tokens=600 + 350 * ask, temperature=temperature)
                except ProviderError as e:
                    log(f"  {cell.cell_id} {spec}: {e}")
                    _append_jsonl(log_path, [{"cell_id": cell.cell_id, "model": spec, "attempt": attempt, "error": str(e)}])
                    break
                items = parse_array(comp.text)
                _append_jsonl(raw_path, [{"cell_id": cell.cell_id, "model": spec, "attempt": attempt, "truncated": comp.truncated,
                                          "stop_reason": comp.stop_reason, "parsed": len(items), "reply": comp.text}])
                kept_rows, kept_lab = [], []
                for text in items:
                    if need - len(kept_rows) <= 0:
                        break
                    if _contains_level_word(text) or text in seen_text or len(text.split()) < 4:
                        continue
                    source_text = None
                    if cell.lang_mode == "arabizi":
                        if arabic_ratio(text) < 0.5:
                            continue  # the model did not write Arabic; nothing to transliterate
                        source_text = text
                        text = transliterate(text, seed=rng.randint(0, 10**6))
                    elif cell.lang_mode in ("msa", "iraqi") and arabic_ratio(text) < 0.6:
                        continue
                    elif cell.lang_mode == "english" and arabic_ratio(text) > 0.2:
                        continue
                    rid = _row_id(inp.policy_id, cell, spec, text)
                    seen_text.add(text)
                    cell_texts[cell.cell_id].append(source_text or text)
                    kept_rows.append({"id": rid, "text": text, "policy_id": inp.policy_id, "lang_mode": cell.lang_mode, "group": cell.topic})
                    kept_lab.append({"id": rid, "topic": cell.topic, "level": cell.level, "lang_mode": cell.lang_mode,
                                     "model": spec, "cell_id": cell.cell_id, "source_text": source_text, "seed": seed,
                                     "text": text})
                _append_jsonl(unl_path, kept_rows)
                _append_jsonl(lab_path, kept_lab)
                _append_jsonl(log_path, [{"cell_id": cell.cell_id, "model": spec, "attempt": attempt, "asked": ask,
                                          "returned": len(items), "kept": len(kept_rows), "truncated": comp.truncated,
                                          "stop_reason": comp.stop_reason,
                                          "input_tokens": comp.input_tokens, "output_tokens": comp.output_tokens}])
                if len(kept_rows) == 0:
                    log(f"  {cell.cell_id} {spec}: attempt {attempt} kept 0 of {len(items)} parsed"
                        f"{' (reply truncated by max_tokens)' if comp.truncated else ''}"
                        f"{' stop_reason=' + comp.stop_reason if comp.stop_reason else ''}; see raw_replies.jsonl")
                    if comp.stop_reason == "refusal" or (not comp.text.strip() and not comp.truncated):
                        break  # the model declined this cell; retrying the same request will not help
                totals[f"{spec}:input_tokens"] += comp.input_tokens
                totals[f"{spec}:output_tokens"] += comp.output_tokens
                totals["rows"] += len(kept_rows)
                have[(cell.cell_id, spec)] += len(kept_rows)
                have_cell[cell.cell_id] += len(kept_rows)
                need -= len(kept_rows)
            if need > 0:
                log(f"  {cell.cell_id} {spec}: short by {need} after {attempt} attempts")
        if ci % 10 == 0 or ci == len(cells):
            log(f"[{ci}/{len(cells)}] cells done, {totals['rows']} new rows, {time.time() - t0:.0f}s")

    labels = _read_jsonl(lab_path)
    diag = topicleak.report(labels)
    diag["tokens"] = {k: v for k, v in totals.items() if k.endswith("_tokens")}
    diag["cells_planned"] = len(cells)
    diag["per_cell_target"] = per_cell
    (out / "diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    return diag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="oil_generic_v1.yaml")
    ap.add_argument("--lexicon", default="lexicon.fictional.yaml")
    ap.add_argument("--harvest", default="csv_harvest_domains_doctypes.json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--models", default="anthropic:claude-sonnet-5-5", help="comma-separated <provider>:<model id>")
    ap.add_argument("--per-cell", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature for OpenRouter models only; omitted by default because several current models reject it")
    ap.add_argument("--limit-cells", type=int, default=None, help="pilot: only the first N cells of the plan")
    ap.add_argument("--batch", type=int, default=10, help="prompts requested per API call (default 10)")
    ap.add_argument("--dry-run", action="store_true", help="use the mock provider; no key, no network")
    ap.add_argument("--list-openrouter-models", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="print the cell plan and exit")
    ap.add_argument("--probe", action="store_true", help="send one tiny request to each model in --models and exit")
    ap.add_argument("--fill", action="store_true", help="only top up cells below --per-cell, using the listed models in order")
    ap.add_argument("--diagnostics-only", action="store_true", help="recompute diagnostics.json for --out and exit")
    args = ap.parse_args(argv)

    if args.probe:
        ok = True
        for spec in [s.strip() for s in args.models.split(",") if s.strip()]:
            prov, model = parse_model_spec(spec)
            try:
                c = PROVIDERS[prov]().complete(model, "Reply with the single word OK.", "ping", max_tokens=50, temperature=None)
                if not c.text.strip():
                    ok = False
                    print(f"FAIL {spec}: empty reply (tokens in/out={c.input_tokens}/{c.output_tokens}); the model is unusable for generation")
                else:
                    print(f"ok   {spec}: reply={c.text.strip()[:20]!r} tokens in/out={c.input_tokens}/{c.output_tokens}")
            except ProviderError as e:
                ok = False
                print(f"FAIL {spec}: {e}")
        return 0 if ok else 1

    if args.list_openrouter_models:
        for m in OpenRouterProvider.list_models():
            pricing = m.get("pricing", {})
            print(f"{m.get('id'):<60} prompt ${pricing.get('prompt')}/tok  completion ${pricing.get('completion')}/tok")
        return 0

    inp = Inputs(Path(args.policy), Path(args.lexicon), Path(args.harvest))
    cells = inp.plan()
    print(f"policy {inp.policy_id}: {len(inp.topics)} topics, {len(cells)} cells "
          f"({len(cells) // len(LANG_MODES)} topic x level cells x {len(LANG_MODES)} language modes), "
          f"target {len(cells) * args.per_cell} prompts")
    if args.plan_only:
        for c in cells:
            print(c.cell_id)
        return 0

    if args.diagnostics_only:
        labels = _read_jsonl(Path(args.out) / "benchmark_generator_labels.jsonl")
        diag = topicleak.report(labels)
        (Path(args.out) / "diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(diag, ensure_ascii=False, indent=2))
        return 0

    providers = {"mock": MockProvider(seed=args.seed)} if args.dry_run else None
    specs = ["mock:mock-a", "mock:mock-b"] if args.dry_run else [s.strip() for s in args.models.split(",") if s.strip()]
    diag = generate(inp, Path(args.out), specs, args.per_cell, args.seed, args.temperature,
                    limit_cells=args.limit_cells, providers=providers, batch=args.batch, fill=args.fill)
    print(json.dumps(diag, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
