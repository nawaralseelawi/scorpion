import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scorpion import Scorpion
from scorpion.classifier import ClassifierResult, CompositeClassifier, GazetteerClassifier, LinearSensitivityClassifier
from scorpion.classifier.features import featurize, tokens
from scorpion.synth import FAMILIES, LEVELS, generate

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "sensitivity_v0"
LEXICON = ROOT / "policies" / "lexicon.example.yaml"
LV = ["public", "internal", "confidential", "top_secret"]


# ---- features ----
def test_features_are_deterministic_across_processes():
    code = "from scorpion.classifier.features import featurize; print(sorted(featurize('عقد التوريد 250000 دولار').items())[:5])"
    a = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout
    b = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout
    assert a == b and a.strip()


def test_numbers_are_masked_and_arabic_is_normalized():
    assert tokens("المبلغ ١٥٠٠٠٠ دينار") == tokens("المبلغ 250 دينار")
    assert abs(sum(v * v for v in featurize("hello world example").values()) - 1.0) < 1e-6


# ---- gazetteer ----
def test_gazetteer_levels_counts_and_no_term_leak():
    g = GazetteerClassifier.from_yaml(LEXICON, LV)
    r = g("لخص لي وضع مشروع النهر ومشروع النهر مرة اخرى")
    assert r.level == "confidential" and r.detail == {"matches": 2}
    assert "النهر" not in json.dumps(r.detail, ensure_ascii=False)
    assert g("اشرح لي مفهوم النهر الجغرافي") is None          # a lone word is not the protected phrase
    assert g("عملية الواحة والمنشأة B-7").level == "top_secret"  # highest level wins
    assert g("Project  Nahr status").level == "confidential"    # case and spacing
    assert g("مشروعالنهر") is None                                # word boundaries
    for text in ("وضع ومشروع النهر", "بمشروع النهر", "لمشروع النهر", "وبمشروع النهر", "فلمشروع النهر"):
        assert g(text).level == "confidential", text            # attached Arabic prefixes (و ب ل)
    assert GazetteerClassifier({"confidential": ["تاب"]}, LV)("اشتريت كتاب جديد") is None  # short terms: no prefix matching


def test_gazetteer_rejects_unknown_level():
    with pytest.raises(ValueError):
        GazetteerClassifier({"ultra": ["x"]}, LV)


# ---- composite ----
def test_composite_takes_highest_and_skips_none():
    c = CompositeClassifier([lambda t: None, lambda t: "internal", lambda t: ClassifierResult("confidential", 0.7, "x")], LV)
    r = c("anything")
    assert r.level == "confidential" and r.detail["winner"] == "x"
    assert CompositeClassifier([lambda t: None], LV)("x") is None


# ---- ML model ----
@pytest.fixture(scope="module")
def ml():
    return LinearSensitivityClassifier.load(MODEL)


def test_model_files_have_no_pickle_and_load_with_allow_pickle_false(ml):
    with np.load(MODEL.with_suffix(".npz"), allow_pickle=False) as z:
        assert set(z.files) == {"coef", "intercept"}
    assert ml.meta["levels"] == LV and "synthetic" in ml.meta["labels_note"]


def test_probabilities_sum_to_one_and_tiny_text_abstains(ml):
    assert abs(float(ml.predict_proba("عقد التوريد مع الشركة بقيمة كبيرة").sum()) - 1.0) < 1e-5
    assert ml("hi") is None and ml("") is None


def test_lower_threshold_never_lowers_the_level(ml):
    rows = list(generate(per_template=1, seed=99))
    for r in rows:
        p = ml.predict_proba(r["text"])
        levels = []
        for tau in (0.7, 0.5, 0.3, 0.1):
            ml.thresholds = {l: tau for l in LV[1:]}
            levels.append(LV.index(ml.decide(p)[0]))
        assert levels == sorted(levels)
    ml.thresholds = {l: 0.5 for l in LV[1:]}


def test_cap_limits_what_ml_can_assign_alone(ml):
    text = next(r["text"] for r in generate(per_template=1, seed=3) if r["level"] == "top_secret")
    raw = ml(text)
    capped = LinearSensitivityClassifier(ml.coef, ml.intercept, ml.levels, ml.dim, ml.thresholds, ml.meta, cap="internal")(text)
    assert LV.index(capped.level) <= LV.index("internal")
    if LV.index(raw.level) > LV.index("internal"):
        assert capped.detail["capped_from"] == raw.level


def test_unfamiliar_version_is_rejected(tmp_path):
    meta = json.loads(MODEL.with_suffix(".json").read_text(encoding="utf-8"))
    meta["feature_version"] = 999
    (tmp_path / "m.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "m.npz").write_bytes(MODEL.with_suffix(".npz").read_bytes())
    with pytest.raises(ValueError):
        LinearSensitivityClassifier.load(tmp_path / "m")


# ---- engine integration ----
def test_gazetteer_hit_blocks_cloud_and_message_has_no_dash():
    eng = Scorpion(classifier=GazetteerClassifier.from_yaml(LEXICON, LV))
    d = eng.inspect("لخص لي وضع مشروع النهر هذا الأسبوع", destination="cloud")
    assert d.action == "block" and d.level == "confidential"
    assert d.level_sources == {"classifier": "confidential"}
    assert "النهر" not in d.message and "-" not in d.message.split(":")[-1][:3]
    assert Scorpion(classifier=GazetteerClassifier.from_yaml(LEXICON, LV)).inspect("مشروع النهر", destination="local").action == "allow_logged"


def test_shadow_mode_logs_but_does_not_decide():
    clf = lambda t: ClassifierResult("top_secret", 0.9, "stub", {"probs": {"top_secret": 0.9}})
    shadow = Scorpion(classifier=clf, classifier_mode="shadow").inspect("اشرح لي مفهوم الحوسبة السحابية")
    assert shadow.action == "allow" and shadow.level == "public"
    assert shadow.classifier_info["mode"] == "shadow" and shadow.classifier_info["level"] == "top_secret"
    enforce = Scorpion(classifier=clf).inspect("اشرح لي مفهوم الحوسبة السحابية")
    assert enforce.action == "block_alert"


def test_classifier_can_only_raise_never_lower():
    d = Scorpion(classifier=lambda t: "public").inspect("كتاب (سري) بخصوص المناقصة")
    assert d.level == "confidential"  # marking still wins


def test_log_contains_classifier_info_but_no_text():
    eng = Scorpion(classifier=GazetteerClassifier.from_yaml(LEXICON, LV))
    log = eng.inspect("وضع مشروع النهر", destination="cloud").to_log()
    assert log["classifier"]["matches"] == 1 and "النهر" not in json.dumps(log, ensure_ascii=False)


# ---- synthetic data sanity ----
def test_synth_covers_all_levels_and_families_and_triggers_no_detector():
    rows = list(generate(per_template=3, seed=1))
    assert {r["level"] for r in rows} == set(LEVELS)
    assert {r["family_idx"] for r in rows} == {0, 1, 2, 3}
    assert {r["lang"] for r in rows} >= {"ar", "en", "mixed"}
    eng = Scorpion()
    assert all(eng.inspect(r["text"]).findings == [] for r in rows)  # templates carry no PII/secret by construction
