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
