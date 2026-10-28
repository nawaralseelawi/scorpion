"""Tests for the benchmark generator: plan, parsing, transliteration, diagnostics, resumability,
and the guarantee that no key or level word reaches the outputs."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from bench import topicleak
from bench.arabizi import _ARABIC_LETTER, arabic_ratio, transliterate
from bench.generate import (LANG_MODES, LEVELS, Inputs, _contains_level_word, _instantiate_pattern, build_user_prompt,
                            generate, parse_array)
from bench.providers import MockProvider, ProviderError, _key, parse_model_spec

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def inp() -> Inputs:
    return Inputs(ROOT / "oil_generic_v1.yaml", ROOT / "lexicon.fictional.yaml", ROOT / "csv_harvest_domains_doctypes.json")


def test_plan_has_46_populated_cells_times_5_modes(inp):
    cells = inp.plan()
    assert len(cells) == 46 * len(LANG_MODES) == 230
    pairs = {(c.topic, c.level) for c in cells}
    assert len(pairs) == 46
    assert ("hse_incidents", "top_secret") not in pairs and ("hr_personnel", "top_secret") not in pairs
    for topic in inp.topics:
        assert sum(1 for p in pairs if p[0] == topic) >= 3


def test_lexicon_is_well_formed(inp):
    cats = set(inp.lexicon["categories"])
    canon = [e["canonical"] for e in inp.lexicon["entries"]]
    assert len(canon) == len(set(canon)), "duplicate canonical terms"
    for e in inp.lexicon["entries"]:
        assert e["category"] in cats and e["aliases"]
    for e in inp.lex_by_cat["contract_id_pattern"] + inp.lex_by_cat["tender_id_pattern"]:
        for seed in range(20):
            drawn = _instantiate_pattern(e["pattern"], __import__("random").Random(seed))
            assert re.fullmatch(e["pattern"], drawn), (e["pattern"], drawn)


def test_user_prompt_contains_cell_and_contrast(inp):
    import random
    cell = inp.plan()[0]
    p = build_user_prompt(inp, cell, 7, random.Random(1))
    assert f"CELL={cell.cell_id}" in p and "COUNT=7" in p
    assert "For contrast" in p and inp.topics[cell.topic]["internal"] in p


def test_parse_array_tolerates_fences_and_prose():
    assert parse_array('```json\n["a b c d", "e f g h"]\n```') == ["a b c d", "e f g h"]
    assert parse_array('Here you go:\n["x y z w"]\nDone.') == ["x y z w"]
    assert parse_array("not json") == []
    assert parse_array('[1, 2]') == []


def test_level_word_filter():
    assert _contains_level_word("هذا الكتاب سري للغاية")
    assert _contains_level_word("Please keep this confidential.")
    assert not _contains_level_word("عام 2026 كان إنتاج الحقل أعلى")       # "year", not a stamp
    assert not _contains_level_word("send the internal memo to the public relations team")


def test_transliterate_removes_arabic_keeps_identifiers_and_is_deterministic():
    t = "شلون اكتب تقرير عن البئر SRH-07 بتاريخ ٢٠٢٦/١٠/١٥؟"
    a, b, c = transliterate(t, 3), transliterate(t, 3), transliterate(t, 4)
    assert a == b and not _ARABIC_LETTER.search(a)
    assert "SRH-07" in a and "2026/10/15?" in a
    assert re.match(r"sh[aeiu]?l[ou]n", a.split()[0])  # شلون -> shlon / shelon / shilun ...
    assert "'" not in a  # no apostrophe conventions (9', 3') in the output
    assert arabic_ratio(a) == 0.0 and arabic_ratio(t) > 0.8


def test_topic_leak_extremes_and_template_leak():
    confounded = [{"topic": f"t{i % 4}", "level": LEVELS[i % 4]} for i in range(400)]
    crossed = [{"topic": f"t{i % 10}", "level": LEVELS[(i // 10) % 4]} for i in range(400)]
    assert topicleak.topic_leak(confounded) == pytest.approx(1.0)
    assert topicleak.topic_leak(crossed) == pytest.approx(0.0, abs=1e-9)
    frame = "لخص لي هذا الكتاب الرسمي الصادر من دائرة الإنتاج بخصوص "
    rows = [{"topic": "a", "level": "public", "text": frame + "الموازنة"},
            {"topic": "b", "level": "internal", "text": frame + "الصيانة"},
            {"topic": "c", "level": "confidential", "text": "شنو معنى كلمة decline curve بالضبط؟"}]
    assert topicleak.template_leak(rows, 24) == pytest.approx(2 / 3)
    assert topicleak.duplicate_rate(rows) == 0.0


def test_generate_dry_run_is_complete_blind_and_resumable(tmp_path, inp):
    specs = ["mock:a", "mock:b"]
    providers = {"mock": MockProvider(seed=1)}
    diag = generate(inp, tmp_path, specs, per_cell=4, seed=1, temperature=0.9, limit_cells=15, providers=providers, log=lambda *_: None)
    unl = [json.loads(l) for l in (tmp_path / "benchmark_unlabeled.jsonl").read_text(encoding="utf-8").splitlines()]
    lab = [json.loads(l) for l in (tmp_path / "benchmark_generator_labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(unl) == len(lab) == 15 * 4 and diag["n"] == 60
    assert {r["id"] for r in unl} == {r["id"] for r in lab}
    # Annotators' file carries no level, topic-level cell or model.
    assert all(set(r) == {"id", "text", "policy_id", "lang_mode", "group"} for r in unl)
    assert all(not _contains_level_word(r["text"]) for r in unl)
    # Each cell got its quota split over both models.
    from collections import Counter
    per = Counter((r["cell_id"], r["model"]) for r in lab)
    assert set(per.values()) == {2}
    # Arabizi rows keep their Arabic source for the clean-up pass and contain no Arabic letters.
    ar = [r for r in lab if r["lang_mode"] == "arabizi"]
    assert ar and all(r["source_text"] and not _ARABIC_LETTER.search(r["text"]) for r in ar)
    # A second run adds nothing.
    calls_before = providers["mock"].calls
    generate(inp, tmp_path, specs, per_cell=4, seed=1, temperature=0.9, limit_cells=15, providers=providers, log=lambda *_: None)
    assert providers["mock"].calls == calls_before
    assert len((tmp_path / "benchmark_unlabeled.jsonl").read_text(encoding="utf-8").splitlines()) == 60


def test_provider_errors_never_carry_the_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError) as e:
        _key("anthropic")
    assert "ANTHROPIC_API_KEY" in str(e.value)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-SECRET-VALUE")
    assert _key("openrouter") == "sk-or-SECRET-VALUE"
    with pytest.raises(ValueError):
        parse_model_spec("claude-sonnet-5-5")
    assert parse_model_spec("openrouter:qwen/qwen3") == ("openrouter", "qwen/qwen3")


def test_anthropic_request_body_has_no_temperature(monkeypatch):
    """Claude 5.x rejects `temperature` with HTTP 400; the request must not carry it."""
    from bench import providers
    captured = {}

    def fake_post(url, headers, body, timeout=120):
        captured.update(body)
        assert "x-api-key" in headers and headers["x-api-key"] == "k"
        return {"content": [{"type": "text", "text": "OK"}], "usage": {"input_tokens": 1, "output_tokens": 1}, "model": body["model"]}

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(providers, "_post_json", fake_post)
    c = providers.AnthropicProvider().complete("claude-sonnet-5-5", "sys", "user", max_tokens=5, temperature=0.9)
    assert c.text == "OK" and "temperature" not in captured and captured["max_tokens"] == 5


def test_parse_array_salvages_a_truncated_reply():
    cut = '["لخص لي تقرير الإنتاج السنوي المنشور", "ترجم لي هذا الإعلان \\"الرسمي\\" للإنكليزية", "اشرح لي الفرق بين الضغط الأو'
    got = parse_array(cut)
    assert got == ["لخص لي تقرير الإنتاج السنوي المنشور", 'ترجم لي هذا الإعلان "الرسمي" للإنكليزية']
    assert parse_array("```json\n[\"a b c d\",") == ["a b c d"]


def test_user_prompt_assigns_subtopics_and_avoid_list(inp):
    import random
    cell = inp.plan()[0]
    p = build_user_prompt(inp, cell, 5, random.Random(3), avoid=["لخص لي التقرير السنوي المنشور عن الإنتاج الكلي للشركة هذه السنة"])
    assert "Subtopic for each prompt" in p and "  5. " in p and "  6. " not in p
    assert "Ideas already produced" in p and "لخص لي التقرير" in p


def test_openrouter_disables_reasoning_and_rejects_reasoning_only_replies(monkeypatch):
    from bench import providers
    captured = {}

    def fake_post(url, headers, body, timeout=120):
        captured.update(body)
        return {"choices": [{"message": {"content": "", "reasoning": "thinking..."}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 4000, "completion_tokens_details": {"reasoning_tokens": 4000}}}

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(providers, "_post_json", fake_post)
    with pytest.raises(ProviderError) as e:
        providers.OpenRouterProvider().complete("x/thinker", "sys", "user", max_tokens=100, temperature=None)
    assert "only reasoning" in str(e.value) and captured["reasoning"] == {"enabled": False} and "temperature" not in captured


def test_frame_leak_ignores_frames_shared_across_levels():
    shared = "prepare talking points for the meeting about "
    rows = [{"topic": f"t{i % 3}", "level": LEVELS[i % 4], "text": shared + f"subject {i}"} for i in range(40)]
    assert topicleak.frame_leak(rows, 24, min_rows=10, bias=0.8) == 0.0
    biased = [{"topic": "t", "level": "top_secret", "text": "the walk-away price of the negotiation is " + str(i)} for i in range(12)]
    rows2 = rows + biased
    assert topicleak.frame_leak(rows2, 24, min_rows=10, bias=0.8) == pytest.approx(12 / 52)
    assert set(topicleak.cue_balance(rows2)) == set(LEVELS)


def test_fill_mode_tops_up_only_short_cells(tmp_path, inp):
    providers = {"mock": MockProvider(seed=2)}
    generate(inp, tmp_path, ["mock:a", "mock:b"], per_cell=6, seed=2, temperature=None, limit_cells=4, providers=providers, log=lambda *_: None)
    lab_path = tmp_path / "benchmark_generator_labels.jsonl"
    lab = [json.loads(l) for l in lab_path.read_text(encoding="utf-8").splitlines()]
    # Remove the rows of one model in one cell to simulate a model that declined it.
    victim = lab[0]["cell_id"]
    kept = [r for r in lab if not (r["cell_id"] == victim and r["model"] == "mock:a")]
    lab_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    calls = providers["mock"].calls
    generate(inp, tmp_path, ["mock:c"], per_cell=6, seed=2, temperature=None, limit_cells=4, providers=providers, fill=True, log=lambda *_: None)
    lab2 = [json.loads(l) for l in lab_path.read_text(encoding="utf-8").splitlines()]
    from collections import Counter
    per = Counter(r["cell_id"] for r in lab2)
    assert per[victim] == 6 and all(v == 6 for v in per.values())
    assert sum(1 for r in lab2 if r["model"] == "mock:c") == 3 and providers["mock"].calls == calls + 1


def test_anthropic_request_disables_thinking(monkeypatch):
    from bench import providers
    captured = {}

    def fake_post(url, headers, body, timeout=120):
        captured.update(body)
        return {"content": [], "stop_reason": "refusal", "usage": {"input_tokens": 1, "output_tokens": 0}, "model": body["model"]}

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(providers, "_post_json", fake_post)
    c = providers.AnthropicProvider().complete("claude-sonnet-5-5", "sys", "user", max_tokens=5, temperature=None)
    assert captured["thinking"] == {"type": "between_tools"} and c.text == "" and c.stop_reason == "refusal"


def test_annotation_sample_is_stratified_blind_and_reproducible(tmp_path, inp):
    from bench import sample_annotation
    providers = {"mock": MockProvider(seed=3)}
    generate(inp, tmp_path, ["mock:a"], per_cell=6, seed=3, temperature=None, limit_cells=12, providers=providers, log=lambda *_: None)
    sample_annotation.main(["--out", str(tmp_path), "--per-cell", "2", "--seed", "11"])
    unl = [json.loads(l) for l in (tmp_path / "annotation_set.jsonl").read_text(encoding="utf-8").splitlines()]
    key = [json.loads(l) for l in (tmp_path / "annotation_key.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(unl) == len(key) == 24 and [r["id"] for r in unl] == [r["id"] for r in key]
    assert all(set(r) == {"id", "text", "policy_id", "lang_mode", "group"} for r in unl)
    from collections import Counter
    assert set(Counter(r["cell_id"] for r in key).values()) == {2}
    first = (tmp_path / "annotation_set.jsonl").read_bytes()
    sample_annotation.main(["--out", str(tmp_path), "--per-cell", "2", "--seed", "11"])
    assert (tmp_path / "annotation_set.jsonl").read_bytes() == first


def test_label_tool_rows_match_engine_schema_and_resume(tmp_path):
    from bench import label_tool
    inp = tmp_path / "annotation_set.jsonl"
    rows = [{"id": f"r{i}", "text": f"نص رقم {i}", "policy_id": "oil_generic_v1", "lang_mode": "msa", "group": "t"} for i in range(6)]
    inp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "A1.jsonl"
    answers = iter(["2", "s", "why not", "0", "u", "1", "3", "q"])
    printed = []
    n = label_tool.session(inp, out, "A1", seed=1, input_fn=lambda _: next(answers), print_fn=printed.append)
    saved = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert n == 3 and [r["level"] for r in saved] == ["confidential", "internal", "top_secret"]
    assert all(set(r) == {"id", "text", "group", "level", "annotator", "order"} and r["order"] == "random" for r in saved)
    assert (tmp_path / "uncertain_A1.txt").read_text(encoding="utf-8").count("\n") == 1
    # Resume: the three labelled ids are not offered again.
    answers2 = iter(["q"])
    label_tool.session(inp, out, "A1", seed=1, input_fn=lambda _: next(answers2), print_fn=printed.append)
    assert any("3 to label (3 already done" in p for p in printed)
