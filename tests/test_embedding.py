import numpy as np
import pytest

pytest.importorskip("sklearn")

from scorpion import Scorpion
from scorpion.classifier import EmbeddingSensitivityClassifier, GazetteerClassifier
from scorpion.classifier.embedding import StubEmbedder, embedder_from_meta, fit_head
from scorpion.classifier.evaluation import confusion, per_level_report, softmax_rows, threshold_sweep
from scorpion.classifier.linear import ordinal_decide, ordinal_decide_batch
from scorpion.probe_set import PROBE
from scorpion.synth import LEVELS, generate

LV = LEVELS


@pytest.fixture(scope="module")
def trained():
    rows = list(generate(per_template=6, seed=5))
    emb = StubEmbedder(256)
    X = emb.encode([r["text"] for r in rows])
    y = np.array([LV.index(r["level"]) for r in rows])
    coef, intercept = fit_head(X, y, C=8.0)
    return EmbeddingSensitivityClassifier(coef, intercept, LV, emb), rows


def test_roundtrip_save_load_gives_identical_probabilities(trained, tmp_path):
    clf, rows = trained
    clf.save(tmp_path / "m")
    loaded = EmbeddingSensitivityClassifier.load(tmp_path / "m")  # rebuilds the stub embedder from meta
    t = rows[0]["text"]
    assert np.allclose(clf.predict_proba(t), loaded.predict_proba(t), atol=1e-6)
    with np.load(tmp_path / "m.npz", allow_pickle=False) as z:
        assert set(z.files) == {"coef", "intercept"}


def test_shape_mismatch_and_bad_cap_and_wrong_kind(trained, tmp_path):
    clf, _ = trained
    with pytest.raises(ValueError):
        EmbeddingSensitivityClassifier(clf.coef, clf.intercept, LV, StubEmbedder(64))
    with pytest.raises(ValueError):
        EmbeddingSensitivityClassifier(clf.coef, clf.intercept, LV, clf.embedder, cap="ultra")
    with pytest.raises(ValueError):
        embedder_from_meta({"type": "mystery"})


def test_returns_result_with_probs_and_abstains_on_tiny_text(trained):
    clf, rows = trained
    r = clf(rows[0]["text"])
    assert r.source == "embedding" and abs(sum(r.detail["probs"].values()) - 1) < 0.01
    assert clf("hi") is None


def test_cap_limits_level(trained):
    clf, rows = trained
    capped = EmbeddingSensitivityClassifier(clf.coef, clf.intercept, LV, clf.embedder, cap="internal")
    for r in rows[::7]:
        out = capped(r["text"])
        assert out is None or LV.index(out.level) <= 1


def test_batch_decision_matches_scalar_decision():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(4), size=200)
    for tau in (0.2, 0.5, 0.8):
        th = {l: tau for l in LV[1:]}
        batch = ordinal_decide_batch(LV, th, probs)
        assert [LV[i] for i in batch] == [ordinal_decide(LV, th, p)[0] for p in probs]


def test_threshold_sweep_is_monotonic_in_recall(trained):
    clf, rows = trained
    X = clf.embedder.encode([r["text"] for r in rows])
    y = np.array([LV.index(r["level"]) for r in rows])
    probs = softmax_rows(X @ clf.coef.T + clf.intercept)
    sweep = threshold_sweep(LV, y, probs, taus=(0.7, 0.5, 0.3))
    recalls = [s["recall_ge_confidential"] for s in sweep]
    assert recalls == sorted(recalls)  # lowering tau never lowers recall


def test_report_helpers_basic():
    y = [0, 1, 2, 3, 3]
    assert per_level_report(LV, y, y)["accuracy"] == 1.0
    assert confusion(LV, y, y)[3][3] == 2


def test_probe_set_is_balanced_and_valid():
    assert len(PROBE) == 24 and {l for _, l in PROBE} == set(LV)
    assert all(sum(1 for _, l in PROBE if l == lv) == 6 for lv in LV)


def test_embedding_plus_gazetteer_in_shadow_mode(trained):
    clf, rows = trained
    from pathlib import Path
    from scorpion.classifier import CompositeClassifier
    lex = GazetteerClassifier.from_yaml(Path(__file__).resolve().parent.parent / "policies" / "lexicon.example.yaml", LV)
    eng = Scorpion(classifier=CompositeClassifier([lex, clf], LV), classifier_mode="shadow")
    d = eng.inspect("لخص لي وضع مشروع النهر هذا الأسبوع")
    assert d.action == "allow" and d.classifier_info["mode"] == "shadow"   # logged, not enforced
    assert d.classifier_info["components"]["gazetteer"]["level"] == "confidential"


def test_safe_name_handles_hub_ids_and_windows_paths():
    from scorpion.classifier.embedding import safe_name
    assert safe_name("intfloat/multilingual-e5-small") == "intfloat_multilingual-e5-small"
    w = safe_name(r"C:\Users\mustafa\models\multilingual-e5-small")
    assert all(ch not in w for ch in '\\/:*?"<>|') and w.endswith("multilingual-e5-small")
    assert len(safe_name("x" * 500)) <= 80
