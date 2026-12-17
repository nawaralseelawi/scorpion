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


# ---------- classifier experiment (protocol of 10 Dec 2026) ----------

def _toy_rows():
    """Three topics x four levels x 6 rows; the level is carried by one word, the topic by another."""
    words = {"public": "alpha", "internal": "bravo", "confidential": "charlie", "top_secret": "delta"}
    rows = []
    for t in ("t1", "t2", "t3"):
        for lv, w in words.items():
            for k in range(6):
                rows.append({"id": f"{t}-{lv}-{k}", "topic": t, "level": lv,
                             "text": f"{w} {w} note about {t} number {k} for the team"})
    return rows


def test_classifier_experiment_keeps_test_and_held_out_topic_out_of_training(monkeypatch):
    import numpy as np
    from baselines import classifier_experiment as ce

    rows = _toy_rows()
    test_ids = {r["id"] for r in rows if r["id"].endswith("-0")}
    X = ce.ngram_matrix([r["text"] for r in rows])
    seen = []
    real_fit = ce.fit

    def spy(Xtr, y, C):
        seen.append(Xtr.shape[0])
        return real_fit(Xtr, y, C)

    monkeypatch.setattr(ce, "fit", spy)
    probs_a, probs_b, record = ce.run_experiment(rows, test_ids, X, (1.0,))
    pool = len(rows) - len(test_ids)
    per_topic_pool = pool // 3
    assert probs_a.shape == probs_b.shape == (len(test_ids), 4)
    assert max(seen) == pool                      # the largest fit is the whole pool, never pool + test
    for t, rec in record["A"].items():
        assert rec["n_train"] == pool - per_topic_pool and rec["n_test"] == 4
    assert record["B"]["n_train"] == pool and record["B"]["n_test"] == len(test_ids)
    test_rows = [r for r in rows if r["id"] in test_ids]
    truth = [ce.LEVELS.index(r["level"]) for r in test_rows]
    assert list(np.argmax(probs_b, axis=1)) == truth    # the level word generalises across topics
    assert list(np.argmax(probs_a, axis=1)) == truth


def test_choose_c_prefers_smaller_c_on_ties():
    from baselines import classifier_experiment as ce
    import numpy as np

    rows = _toy_rows()
    X = ce.ngram_matrix([r["text"] for r in rows])
    y = np.array([ce.LEVELS.index(r["level"]) for r in rows])
    topics = np.array([r["topic"] for r in rows])
    best, scores = ce.choose_c(X, y, topics, (8.0, 32.0))
    assert scores["8.0"] == scores["32.0"] == 1.0 and best == 8.0


def test_lookup_classifier_raises_level_inside_engine(tmp_path):
    import numpy as np
    from baselines import classifier_experiment as ce

    rows = [{"id": "a", "text": "please summarise the weekly schedule"},
            {"id": "b", "text": "please summarise the weekly plan"}]
    probs = np.array([[0.05, 0.05, 0.8, 0.1], [0.9, 0.05, 0.03, 0.02]])
    out = tmp_path / "p.jsonl"
    ce.write_engine_preds(out, "scorpion+toy", rows, probs, REPO / "oil_generic_v1.yaml")
    got = {json.loads(l)["id"]: json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()}
    assert got["a"]["level"] == "confidential" and got["a"]["intervene"] is True
    assert got["b"]["level"] == "public" and got["b"]["intervene"] is False
    assert "text" not in out.read_text(encoding="utf-8")


def test_report_metrics():
    from baselines import classifier_report as cr

    assert cr.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert cr.auroc([0.5], [0.5]) == 0.5
    assert cr.auroc([], [0.1]) is None
    pos, neg = [0.9, 0.7, 0.3], [0.8, 0.2, 0.1, 0.05]
    assert cr.recall_at_fpr(pos, neg, 0.0) == 1 / 3     # only 0.9 is above every negative
    assert cr.recall_at_fpr(pos, neg, 0.25) == 1.0      # one false positive allowed (0.8): threshold 0.3
    assert cr.f1([(True, True), (True, False), (False, True)]) == 0.5


# ---------- number-presence baseline ----------

def test_number_baseline_counts_ascii_and_arabic_digits_and_writes_no_text(tmp_path):
    from baselines import number_baseline as nb

    assert nb.count_numbers("no figures in this request at all") == 0
    assert nb.count_numbers("the contract is worth 4,200,000 dollars") >= 1
    assert nb.count_numbers("قيمة العقد ٤٥٠٠ دينار") >= 1          # Arabic-Indic digits
    assert nb.count_numbers("well SRH-12 produced 4200 barrels") >= 2   # identifier with a digit, then a quantity
    assert nb.predict("please review the weekly schedule") == {"intervene": False, "level": None, "action": None,
                                                              "detail": {"n_numbers": 0}}
    inp = _rows(tmp_path, ["budget is 12 million", "no number here"])
    out = tmp_path / "preds.jsonl"
    assert nb.main(["--input", str(inp), "--output", str(out)]) == 0
    got = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [g["intervene"] for g in got] == [True, False]
    assert all(g["system"] == "number_rule" and g["level"] is None for g in got)
    assert "million" not in out.read_text(encoding="utf-8")


# ---------- gold file for scoring ----------

def test_make_gold_joins_released_expert_labels_with_benchmark_fields(tmp_path):
    from baselines import make_gold

    out = tmp_path / "gold.jsonl"
    assert make_gold.main(["--output", str(out)]) == 0
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    expert_ids = {l.strip() for l in (REPO / "benchmark" / "v1" / "expert_ids.txt").read_text().splitlines() if l.strip()}
    assert {r["id"] for r in rows} == expert_ids and len(rows) == 460
    assert all(r["level"] in LEVELS and r["text"] and r["lang_mode"] and r["topic"] for r in rows)
    with pytest.raises(SystemExit):
        make_gold.join([{"id": "missing-id", "level": "public"}], [])
    with pytest.raises(SystemExit):
        make_gold.join([{"id": rows[0]["id"], "level": "secret"}], rows)


def test_solver_tolerance_reaches_the_fit_and_an_unconverged_fit_stops(monkeypatch):
    import numpy as np
    import pytest
    from baselines import classifier_experiment as ce

    rows = _toy_rows()
    X = ce.ngram_matrix([r["text"] for r in rows])
    y = np.array([ce.LEVELS.index(r["level"]) for r in rows])
    monkeypatch.setitem(ce.SOLVER, "tol", ce.DEFAULT_TOL)
    monkeypatch.setitem(ce.SOLVER, "max_iter", ce.MAX_ITER)
    loose = ce.fit(X, y, 32.0)
    assert loose.tol == ce.DEFAULT_TOL and loose.max_iter == ce.MAX_ITER     # defaults are those of the first run
    ce.set_solver(1e-8, 100000)
    tight = ce.fit(X, y, 32.0)
    assert tight.tol == 1e-8 and int(tight.n_iter_.max()) >= int(loose.n_iter_.max())
    ce.set_solver(1e-10, 100000)
    tighter = ce.fit(X, y, 32.0)
    assert ce.decide(ce.proba(tight, X)) == ce.decide(ce.proba(tighter, X))   # decisions are stable once converged
    assert float(np.abs(tight.coef_ - tighter.coef_).max()) < 1e-3
    ce.set_solver(1e-8, 1)
    with pytest.raises(SystemExit, match="max_iter"):
        ce.fit(X, y, 32.0)
    with pytest.raises(SystemExit):
        ce.set_solver(0.0, 10)


# ---------- saved benchmark classifier ----------

def test_train_benchmark_classifier_excludes_test_rows_and_round_trips(tmp_path):
    from baselines import train_benchmark_classifier as tb
    from scorpion.classifier.linear import LinearSensitivityClassifier

    rows = _toy_rows()
    test_ids = {r["id"] for r in rows if r["id"].endswith("-0")}
    clf, n = tb.train(rows, test_ids, C=1.0)
    assert n == len(rows) - len(test_ids)
    clf.save(tmp_path / "m")
    loaded = LinearSensitivityClassifier.load(tmp_path / "m")
    for r in rows:
        if r["id"] in test_ids:
            assert loaded(r["text"]).level == r["level"]


def test_shipped_benchmark_classifier_matches_its_metadata():
    from scorpion.classifier.linear import LinearSensitivityClassifier

    prefix = REPO / "models" / "sensitivity_bench_v1"
    meta = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["n_train"] == 4140 and meta["C"] == 32.0 and meta["levels"] == LEVELS
    assert meta["tol"] == 1e-8 and meta["max_iter"] == 100000      # the setting of the paper from draft 0.7 on
    assert meta["test_ids_sha256"] == common.sha256_file(REPO / "benchmark" / "v1" / "expert_ids.txt")
    clf = LinearSensitivityClassifier.load(prefix)
    assert clf.coef.shape == (4, meta["dim"])


def test_strict_number_rule_ignores_arabizi_letter_digits(tmp_path):
    """Regression for the exploratory check of 16 Dec 2026: digits that Arabizi uses as letters are not numbers."""
    from baselines import number_baseline as nb

    assert nb.count_numbers("3ndna mo3amala ma7ad yedri biha") >= 1          # the paper's rule fires on Arabizi
    assert nb.count_standalone_numbers("3ndna mo3amala ma7ad yedri biha") == 0
    assert nb.count_standalone_numbers("el 3aqd qimta 4,200,000 dolar") == 1   # a real quantity in Arabizi text
    assert nb.count_standalone_numbers("\u0642\u064a\u0645\u0629 \u0627\u0644\u0639\u0642\u062f \u0664\u0665\u0660\u0660 \u062f\u064a\u0646\u0627\u0631") == 1  # Arabic-Indic digits
    assert nb.count_standalone_numbers("well SRH-12 produced 4200 barrels on 14/10/2026") == 3
    assert nb.count_standalone_numbers("the 10km line and well BU14") == 0     # attached to Latin letters
    assert nb.count_standalone_numbers("flags 85% of them at 0.5") == 2
    assert nb.predict_strict("no figures in this request at all") == {"intervene": False, "level": None,
                                                                      "action": None, "detail": {"n_numbers": 0}}
    inp = _rows(tmp_path, ["budget is 12 million", "3ndna shi mo7taram"])
    out = tmp_path / "strict.jsonl"
    assert nb.main(["--strict", "--input", str(inp), "--output", str(out)]) == 0
    got = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [g["intervene"] for g in got] == [True, False]
    assert all(g["system"] == "number_rule_strict" and g["level"] is None for g in got)
    assert "budget" not in out.read_text(encoding="utf-8")

