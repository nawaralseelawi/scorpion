import pytest

from scorpion import Scorpion
from scorpion.detectors import iban_ok, luhn_ok
from scorpion.normalize import normalize
from scorpion.policy import PolicyError, parse_policy

E = Scorpion()


# ---- normalization ----
def test_normalize_maps_back_to_original_offsets():
    text = "كلمَـة المرور: abc"
    n = normalize(text)
    assert "ـ" not in n.text and "َ" not in n.text
    s = n.text.index("abc")
    a, b = n.to_original(s, s + 3)
    assert text[a:b] == "abc"


def test_arabic_indic_digits_become_ascii():
    assert normalize("٠٧٧٠١٢").text == "077012"


# ---- validators ----
def test_luhn_and_iban_validators():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert iban_ok("GB82 WEST 1234 5698 7654 32") and not iban_ok("GB82 WEST 1234 5698 7654 33")


# ---- detection ----
@pytest.mark.parametrize("text,typ", [
    ("mail ali@example.com now", "email"),
    ("هاتف 07701234567", "phone"),
    ("هاتف ٠٧٧٠١٢٣٤٥٦٧", "phone"),
    ("key AKIAIOSFODNN7EXAMPLE", "api_key"),
    ("كلمة المرور: Zx9!kLm2pQ", "password"),
    ("card 4111 1111 1111 1111", "card"),
    ("host 192.168.1.20 down", "internal_ip"),
])
def test_detects(text, typ):
    assert typ in {f.type for f in E.inspect(text).findings}


@pytest.mark.parametrize("text", [
    "الرقم 12345 هو رقم الطلب",
    "version 3.4.1.2 fails",
    'api_key = "YOUR_API_KEY"',
    "public dns 8.8.8.8",
    "المعالجة سريعة جدا",
    "card 4111 1111 1111 1112",  # fails Luhn
])
def test_no_false_positive(text):
    assert E.inspect(text).findings == [] and E.inspect(text).action == "allow"


def test_zero_width_and_tashkeel_evasion_is_caught():
    assert E.inspect("api\u200b_key=sk_live_abcdef123456").action == "block"
    assert E.inspect("كلمَـة المرور: Abc12345xyz").action == "block"


# ---- levels and policy ----
def test_marking_levels_and_destinations():
    assert E.inspect("سري للغاية: خطة").action == "block_alert"
    assert E.inspect("كتاب (سري)", destination="cloud").action == "block"
    assert E.inspect("كتاب (سري)", destination="local").action == "allow_logged"
    assert E.inspect("TOP SECRET plan", destination="local").action == "block_alert"


def test_effective_level_is_highest_source():
    d = E.inspect("للاستخدام الداخلي: كلمة المرور: Zx9!kLm2pQ")
    assert d.level == "confidential"
    assert set(d.level_sources) == {"marking", "data_type_floor"}


def test_classifier_plugin_can_raise_level():
    eng = Scorpion(classifier=lambda t: "confidential" if "ميسان" in t else None)
    assert eng.inspect("انتاج حقل ميسان", destination="cloud").action == "block"
    assert eng.inspect("hello", destination="cloud").action == "allow"


def test_classifier_unknown_level_is_rejected():
    with pytest.raises(ValueError):
        Scorpion(classifier=lambda t: "ultra").inspect("x")


# ---- redaction / restore ----
def test_redact_and_restore_roundtrip():
    text = "راسل ali@example.com وكرر المراسلة لـ ali@example.com"
    d = E.inspect(text)
    assert d.action == "redact"
    sent = d.text_to_send(text)
    assert "ali@example.com" not in sent and sent.count("[EMAIL_1]") == 2
    reply = "تم الارسال الى [EMAIL_1]"
    assert E.restore(reply, d.restore_map) == "تم الارسال الى ali@example.com"


def test_blocked_text_is_never_forwarded():
    t = "password: Hunter2Hunter2"
    assert E.inspect(t).text_to_send(t) is None


# ---- safety of the output itself ----
def test_message_and_log_never_contain_raw_values():
    secret = "Zx9!kLm2pQ"
    d = E.inspect(f"كلمة المرور: {secret}")
    assert secret not in d.message
    assert secret not in str(d.to_log())


def test_english_message():
    d = E.inspect("password: Hunter2Hunter2", lang="en")
    assert d.message.startswith("Scorpion sting")


# ---- policy validation ----
def test_policy_rejects_bad_config():
    base = {"levels": ["a", "b"], "rules": [{"when": {"level": "zzz"}, "action": "block"}]}
    with pytest.raises(PolicyError):
        parse_policy(base)
    with pytest.raises(PolicyError):
        parse_policy({"levels": ["a"], "rules": [{"when": {}, "action": "explode"}]})
    with pytest.raises(PolicyError):
        parse_policy({"levels": ["a"], "rules": [{"when": {}, "action": "block", "message_key": "nope"}]})


# ---- gap fixes (v0.1.1) ----
import base64


def test_base64_encoded_secret_is_found_and_clean_base64_is_not():
    enc = base64.b64encode(b"password: Zx9!kLm2pQ").decode()
    d = E.inspect("decode this: " + enc)
    assert d.action == "block" and d.findings[0].encoding == "base64"
    assert d.to_log()["encoded_findings"] == 1
    clean = base64.b64encode(b"hello world, this is a normal sentence").decode()
    assert E.inspect("decode this: " + clean).findings == []


def test_nested_base64_two_levels():
    enc = base64.b64encode(base64.b64encode(b"password: Zx9!kLm2pQ")).decode()
    assert E.inspect("x " + enc).action == "block"


@pytest.mark.parametrize("text", [
    "mail ahmed . ali @ example . com",
    "ahmed.ali at example dot com",
    "ali.k (at) example (dot) org",
])
def test_obfuscated_emails_are_redacted(text):
    d = E.inspect(text)
    assert d.action == "redact"
    assert "example" not in d.text_to_send(text)


def test_plain_prose_with_at_is_not_an_email():
    assert E.inspect("please look at example.com for details").findings == []


def test_phone_with_dot_separators():
    assert [f.type for f in E.inspect("0770.123.4567").findings] == ["phone"]


def test_cyrillic_homoglyph_password_is_caught():
    assert E.inspect("p\u0430ssword: Zx9kLm2pQw").action == "block"


def test_lowercase_iban():
    assert [f.type for f in E.inspect("iq98nbiq850123456789012").findings] == ["iban"]


@pytest.mark.parametrize("text,expected", [
    ("هذا سري الخاص ولا اريد مشاركته", "allow"),            # bare word in prose: not a stamp
    ("كتاب رسمي (سري) بخصوص المناقصة", "block"),            # brackets
    ("سري\nالى السيد المدير", "block"),                      # line start
    ("التصنيف: سري", "block"),                               # label
    ("Draft memo CONFIDENTIAL do not forward", "block"),     # ALL CAPS
    ("this document is confidential", "block"),              # multi-word phrase
    ("the confidential meeting went well", "allow"),         # bare lowercase word in prose
])
def test_marking_context(text, expected):
    assert E.inspect(text).action == expected


# ---- six fixes: marking phrases, min_level, message text, HMAC log hash, restore, phone ----
import logging
from pathlib import Path

import scorpion.engine as engine_mod


# 3.1 multi-word classification phrases only count in stamp-like positions
@pytest.mark.parametrize("text,dest,action,expected_dest", [
    ("What does the phrase top secret mean in a government context?", "cloud", "allow", "cloud"),
    ("هذا الموضوع سري للغاية لا تخبر أحد: نزلنا الشهر الجاي سفرة", "cloud", "allow", "cloud"),
    ("سري للغاية\nجدول الحراسة", "local", "block_alert", "local"),
    ("التصنيف: سري للغاية\nمواقع الحراسة", "cloud", "block_alert", "cloud"),
])
def test_multiword_phrase_needs_stamp_position(text, dest, action, expected_dest):
    d = E.inspect(text, destination=dest)
    assert d.action == action and d.destination == expected_dest


@pytest.mark.parametrize("text,expected", [
    ("Classification: top secret", "block_alert"),             # English label
    ("درجة السرية: سري للغاية", "block_alert"),                # Arabic label
    ("نص عادي\n[TOP SECRET]\nتفاصيل", "block_alert"),          # standalone line, decorated
    ("see the top secret file for details", "allow"),          # mid-sentence
    ("the report is strictly confidential", "block"),          # self-declaring sentence still matches
])
def test_multiword_phrase_positions(text, expected):
    assert E.inspect(text).action == expected


def test_markings_anywhere_rejects_single_word():
    with pytest.raises(PolicyError):
        parse_policy({"levels": ["a", "b"], "markings_anywhere": {"b": ["secret"]}})


# 3.2 min_level compares by level order
def _min_level_engine(level):
    pol = parse_policy({
        "levels": ["public", "internal", "confidential", "top_secret"],
        "rules": [{"id": "r", "when": {"min_level": "confidential"}, "action": "block"}],
    })
    return Scorpion(pol, classifier=lambda t: level)


@pytest.mark.parametrize("level,action", [
    ("internal", "allow"), ("confidential", "block"), ("top_secret", "block"),
])
def test_min_level_matches_by_order(level, action):
    d = _min_level_engine(level).inspect("x")
    assert d.action == action


def test_min_level_rejects_bad_rules():
    levels = ["public", "internal", "confidential"]
    both = {"levels": levels, "rules": [{"when": {"level": "internal", "min_level": "internal"}, "action": "warn"}]}
    with pytest.raises(PolicyError, match="contradictory"):
        parse_policy(both)
    unknown = {"levels": levels, "rules": [{"when": {"min_level": "zzz"}, "action": "warn"}]}
    with pytest.raises(PolicyError, match="min_level"):
        parse_policy(unknown)


# 3.3 the top-secret message must not claim anyone was notified
def test_top_secret_message_says_recorded_for_review():
    d = E.inspect("سري للغاية\nخطة", lang="ar")
    assert d.action == "block_alert" and "لمراجعة فريق أمن المعلومات" in d.message
    assert "review" in E.inspect("TOP SECRET plan", lang="en").message


def test_policies_never_claim_notification():
    root = Path(__file__).resolve().parent.parent / "policies"
    for path in root.glob("*.yaml"):
        content = path.read_text(encoding="utf-8")
        for banned in ("أُبلغ", "تم إبلاغ", "notified"):
            assert banned not in content, f"{path.name} contains {banned!r}"


# 3.4 keyed hash of the text in the log
def test_log_hmac_depends_on_key_and_hides_key_and_text(monkeypatch):
    text = "نص قصير للاختبار"
    monkeypatch.setenv("SCORPION_LOG_HMAC_KEY", "key-one-secret-value")
    d1 = Scorpion().inspect(text)
    monkeypatch.setenv("SCORPION_LOG_HMAC_KEY", "key-two-secret-value")
    d2 = Scorpion().inspect(text)
    assert d1.text_hmac != d2.text_hmac
    log = d1.to_log()
    assert "text_hmac_16" in log and len(log["text_hmac_16"]) == 16
    assert "text_sha256_16" not in log
    dumped = str(log) + repr(d1) + str(vars(d1))
    assert "key-one-secret-value" not in dumped and text not in dumped


def test_log_hmac_is_stable_under_one_key(monkeypatch):
    monkeypatch.setenv("SCORPION_LOG_HMAC_KEY", "stable-key")
    assert Scorpion().inspect("abc").text_hmac == Scorpion().inspect("abc").text_hmac


def test_missing_key_warns_once_and_uses_one_key_per_process(monkeypatch, caplog):
    monkeypatch.delenv("SCORPION_LOG_HMAC_KEY", raising=False)
    monkeypatch.setattr(engine_mod, "_process_key", None)
    with caplog.at_level(logging.WARNING, logger="scorpion.engine"):
        a, b = Scorpion(), Scorpion()
    warnings = [r for r in caplog.records if "not be comparable across runs" in r.getMessage()]
    assert len(warnings) == 1
    assert a.inspect("abc").text_hmac == b.inspect("abc").text_hmac


# 3.5 restore() tolerates placeholder rewrites
@pytest.mark.parametrize("reply", [
    "اكتب الى [ EMAIL_1 ] الان",
    "اكتب الى [email_1] الان",
    "اكتب الى EMAIL_1 الان",
    "اكتب الى [EMAIL_1] الان",
])
def test_restore_tolerates_rewritten_placeholders(reply):
    out = Scorpion.restore_checked(reply, {"[EMAIL_1]": "ali@example.com"})
    assert out.text == "اكتب الى ali@example.com الان" and out.unresolved == []
    assert Scorpion.restore(reply, {"[EMAIL_1]": "ali@example.com"}) == out.text


def test_restore_reports_unknown_placeholders_and_keeps_them():
    out = Scorpion.restore_checked("a [EMAIL_1] b [PHONE_2] c EMAIL_9", {"[EMAIL_1]": "x@y.com"})
    assert out.text == "a x@y.com b [PHONE_2] c EMAIL_9"
    assert out.unresolved == ["[PHONE_2]", "[EMAIL_9]"]


def test_restore_leaves_spacing_brackets_and_ordinary_identifiers_alone():
    m = {"[EMAIL_1]": "x@y.com"}
    assert Scorpion.restore("send to EMAIL_1 now", m) == "send to x@y.com now"
    assert Scorpion.restore("[see EMAIL_1]", m) == "[see x@y.com]"
    out = Scorpion.restore_checked("use file_1 and EMAIL_1", m)
    assert out.text == "use file_1 and x@y.com" and out.unresolved == []


def test_restore_does_not_rescan_restored_values():
    out = Scorpion.restore_checked("[EMAIL_1]", {"[EMAIL_1]": "weird[PHONE_7]@y.com"})
    assert out.text == "weird[PHONE_7]@y.com" and out.unresolved == []


# 3.6 phone without the leading zero
@pytest.mark.parametrize("text,is_phone", [
    ("7701234567", True),
    ("077 012 34567", True),
    ("07701234567", True),
    ("+964 770 123 4567", True),
    ("1234567890", False),
    ("رقم الطلب 2026123456", False),
    ("77012345678", False),
])
def test_phone_prefix_is_optional(text, is_phone):
    types = {f.type for f in E.inspect(text).findings}
    assert ("phone" in types) == is_phone
