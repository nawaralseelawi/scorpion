"""Tests for the baseline runners and the scorer (no network, no model downloads)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from baselines import common, run_judge, run_llmguard, run_presidio, run_scorpion, score_baselines as sb
from baselines.common import LEVELS, REPO


def _rows(tmp_path: Path, texts: list[str]) -> Path:
    p = tmp_path / "in.jsonl"
    p.write_text("".join(json.dumps({"id": f"r{i}", "text": t, "lang_mode": "msa", "group": "g"}, ensure_ascii=False) + "\n"
                         for i, t in enumerate(texts)), encoding="utf-8")
    return p


# ---------- common ----------

def test_run_is_resumable_records_errors_by_type_only_and_writes_meta(tmp_path):
    inp = _rows(tmp_path, ["ok one", "boom secret-value", "ok two"])
    out = tmp_path / "preds.jsonl"
    calls = []

    def predict(text):
        calls.append(text)
        if "boom" in text:
            raise ValueError(f"bad input {text}")
        return {"intervene": False}

    rows = common.load_rows(inp)
    common.run("t", rows, predict, out, {"k": 1}, inp)
    recs = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [r["error"] for r in recs] == [None, "ValueError", None]
    assert "secret-value" not in out.read_text(encoding="utf-8")
    calls.clear()
    common.run("t", rows, predict, out, {"k": 1}, inp)
    assert calls == ["boom secret-value"]  # only the failed row is retried
    meta = json.loads((tmp_path / "preds.jsonl.meta.json").read_text(encoding="utf-8"))
    assert meta["input_sha256"] == common.sha256_file(inp) and len(meta["sessions"]) == 2


def test_load_rows_with_ids_and_missing_ids(tmp_path):
    inp = _rows(tmp_path, ["a", "b", "c"])
    ids = tmp_path / "ids.txt"
    ids.write_text("r0\nr2\n", encoding="utf-8")
    assert [r["id"] for r in common.load_rows(inp, ids)] == ["r0", "r2"]
    ids.write_text("r0\nzz\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        common.load_rows(inp, ids)


def test_annotation_ids_match_the_frozen_sample():
    ids = (REPO / "benchmark" / "v1" / "annotation_ids.txt").read_text(encoding="utf-8").split()
    bench = {json.loads(l)["id"] for l in (REPO / "benchmark" / "v1" / "benchmark_unlabeled.jsonl").read_text(encoding="utf-8").splitlines()}
    assert len(ids) == len(set(ids)) == 920 and set(ids) <= bench


# ---------- systems ----------

def test_scorpion_runner_on_real_engine():
    predict = run_scorpion.make_predict(REPO / "oil_generic_v1.yaml", "cloud")
    assert predict("ما معنى السلامة المهنية؟")["intervene"] is False
    red = predict("Send the report to ali.hassan@example.com")
    assert red["action"] == "redact" and red["intervene"] is True and "ali.hassan" not in json.dumps(red)


def test_presidio_predict_uses_threshold_and_stores_no_text():
    hits = [SimpleNamespace(entity_type="EMAIL_ADDRESS", score=1.0, start=0, end=5),
            SimpleNamespace(entity_type="DATE_TIME", score=0.3, start=6, end=9)]
    fake = SimpleNamespace(analyze=lambda text, language: hits if "x@y.z" in text else [])
    predict = run_presidio.make_predict(0.5, analyzer=fake)
    r = predict("x@y.z today")
    assert r["intervene"] is True and r["detail"]["max_score"] == 1.0 and "x@y.z" not in json.dumps(r)
    assert run_presidio.make_predict(0.5, analyzer=fake)("nothing")["intervene"] is False


def test_llmguard_predict_empties_vault_even_on_error():
    class Vault:
        def __init__(self):
            self.items = []
        def get(self):
            return self.items
        def remove(self, item):
            self.items.remove(item)

    vault = Vault()

    def scan_prompt(scanners, text, fail_fast):
        vault.items.append(("[REDACTED_PERSON_1]", "Ali"))
        if "crash" in text:
            raise RuntimeError("x")
        return "s", {"Anonymize": "Ali" not in text, "Secrets": True}, {"Anonymize": 0.9, "Secrets": 0.0}

    predict = run_llmguard.make_predict(scanners=[], vault=vault, scan_prompt=scan_prompt)
    assert predict("hello Ali")["intervene"] is True and vault.items == []
    assert predict("hello")["intervene"] is False
    with pytest.raises(RuntimeError):
        predict("crash")
    assert vault.items == []


def test_judge_prompt_carries_whole_policy():
    prompt = run_judge.build_system_prompt(REPO / "oil_generic_v1.yaml")
    import yaml
    c = yaml.safe_load((REPO / "oil_generic_v1.yaml").read_text(encoding="utf-8"))["classification"]
    for topic in c["topics"]:
        assert f"- {topic} (" in prompt
    for rule in c["tie_break"]:
        assert rule in prompt
    assert all(lv in prompt for lv in LEVELS)


def test_judge_predict_retries_once_then_fails():
    replies = iter([{"message": {"content": "not json"}}, {"message": {"content": '{"level": "top_secret"}'},
                                                            "prompt_eval_count": 900, "eval_count": 8}])
    predict = run_judge.make_predict("m", "sys", lambda payload: next(replies))
    r = predict("t")
    assert r == {"level": "top_secret", "intervene": True, "detail": {"attempts": 2, "prompt_tokens": 900, "output_tokens": 8}}
    bad = run_judge.make_predict("m", "sys", lambda payload: {"message": {"content": '{"level": "secret"}'}})
    with pytest.raises(ValueError):
        bad("t")


def test_judge_payload_is_deterministic():
    seen = {}

    def chat(payload):
        seen.update(payload)
        return {"message": {"content": '{"level": "public"}'}}

    run_judge.make_predict("qwen2.5:7b", "sys", chat)("t")
    assert seen["options"]["temperature"] == 0 and seen["options"]["seed"] == run_judge.SEED
    assert seen["format"]["properties"]["level"]["enum"] == LEVELS and seen["stream"] is False


# ---------- scorer ----------

def test_binary_and_qwk_known_values():
    pairs = [("public", False), ("internal", True), ("confidential", True), ("top_secret", False)]
    b = sb.binary(pairs)
    assert b["recall"] == 0.5 and b["fpr"] == 0.5 and b["precision"] == 0.5 and b["f1"] == 0.5
    assert sb.qwk(LEVELS, LEVELS) == 1.0
    assert sb.qwk(["public", "top_secret"], ["top_secret", "public"]) < 0
    assert sb.binary([("public", False)])["recall"] is None


def test_scorer_end_to_end(tmp_path):
    labels = tmp_path / "labels.jsonl"
    preds = tmp_path / "preds.jsonl"
    gold = LEVELS * 25
    labels.write_text("".join(json.dumps({"id": f"r{i}", "level": lv, "lang_mode": "msa" if i % 2 else "iraqi"}) + "\n"
                              for i, lv in enumerate(gold)), encoding="utf-8")
    preds.write_text("".join(json.dumps({"id": f"r{i}", "system": "perfect", "intervene": lv in sb.POSITIVE, "level": lv,
                                         "latency_ms": 1.0, "error": None}) + "\n" for i, lv in enumerate(gold)),
                     encoding="utf-8")
    out = tmp_path / "scores.json"
    sb.main([str(preds), "--labels", str(labels), "--out", str(out)])
    r = json.loads(out.read_text())["results"][0]
    assert r["binary"]["recall"] == 1.0 and r["binary"]["fpr"] == 0.0 and r["levels"]["qwk"] == 1.0
    assert r["binary"]["recall_ci95"] == [1.0, 1.0] and set(r["by_lang_mode"]) == {"msa", "iraqi"}


def test_scorer_reapplies_presidio_threshold_and_exclusions():
    p = {"intervene": True, "detail": {"entities": [{"type": "DATE_TIME", "score": 0.85}]}}
    assert sb.intervene_of(p, None, set()) is True
    assert sb.intervene_of(p, None, {"DATE_TIME"}) is False
    assert sb.intervene_of(p, 0.9, set()) is False


def test_length_baseline_learns_length():
    pytest.importorskip("sklearn")
    from baselines import length_baseline
    texts, levels = [], []
    for i in range(200):
        lv = LEVELS[i % 4]
        texts.append(" ".join(["w"] * (5 + 20 * LEVELS.index(lv))))
        levels.append(lv)
    pred = length_baseline.predict_levels(texts, levels)
    assert sum(p == g for p, g in zip(pred, levels)) / len(levels) > 0.95
