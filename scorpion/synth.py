"""Synthetic labeled prompts (benchmark layer 6 seed): Arabic / English / mixed.

IMPORTANT LIMITS (read before trusting any number computed on this data):
* The sensitivity labels below are ILLUSTRATIVE choices made by the authors, not an institution's
  official classification. The boundary between `confidential` and `top_secret` in particular is a
  policy decision; replace these templates and labels with ones reviewed by the target institution.
* Everything is template-generated. Models score unrealistically well when train and test share
  templates, so evaluation must hold out whole template FAMILIES (see `family_idx`).
* No real documents, people, companies or facilities are used; all names, codes and amounts are fake.

Each sample = a level-neutral instruction wrapper ("summarize this:") around a level-specific
content snippet, so the classifier must learn the content, not the instruction.
"""
from __future__ import annotations

import argparse
import json
import random
from typing import Iterator

LEVELS = ["public", "internal", "confidential", "top_secret"]

# ---------------------------------------------------------------- slots
CONCEPTS = [
    ("إدارة المخاطر", "risk management"), ("العقود الحكومية", "government contracts"),
    ("الأمن السيبراني", "cybersecurity"), ("الحوسبة السحابية", "cloud computing"),
    ("المناقصات العامة", "public tenders"), ("خطط الطوارئ", "emergency planning"),
    ("تصنيف المعلومات", "information classification"), ("الموازنة العامة", "public budgeting"),
]
FIELDS = [
    ("هندسة الحاسوب", "computer engineering"), ("المحاسبة", "accounting"),
    ("الهندسة المدنية", "civil engineering"), ("الموارد البشرية", "human resources"),
    ("الصيانة الصناعية", "industrial maintenance"),
]
DEPTS = [
    ("قسم المشتريات", "Procurement Department"), ("قسم الموارد البشرية", "HR Department"),
    ("قسم تقنية المعلومات", "IT Department"), ("قسم الصيانة", "Maintenance Department"),
    ("قسم السلامة", "Safety Department"), ("قسم العقود", "Contracts Department"),
    ("قسم الحسابات", "Accounts Department"),
]
SITES = [
    ("الموقع A-%d", "Site A-%d"), ("محطة الضخ P-%d", "Pump Station P-%d"),
    ("حقل الاختبار F-%d", "Test Field F-%d"), ("المنشأة B-%d", "Facility B-%d"),
]
VENDORS = [
    ("شركة النهر للخدمات", "Nahr Services Co."), ("شركة الأفق للمقاولات", "Ufuq Contracting"),
    ("مجموعة الواحة التجارية", "Wahat Trading Group"), ("شركة الجسر للتجهيزات", "Jisr Supply Company"),
]
MONTHS = [
    ("يناير", "January"), ("فبراير", "February"), ("مارس", "March"), ("أبريل", "April"),
    ("مايو", "May"), ("يونيو", "June"), ("يوليو", "July"), ("أغسطس", "August"),
    ("سبتمبر", "September"), ("أكتوبر", "October"), ("نوفمبر", "November"), ("ديسمبر", "December"),
]

# ---------------------------------------------------------------- templates
# level -> list of families; family index = position (used for leave-one-family-out evaluation)
FAMILIES: dict[str, list[tuple[str, dict[str, list[str]]]]] = {
    "public": [
        ("pub_concepts", {
            "ar": ["اشرح لي مفهوم {c1} بشكل مبسط مع مثال عملي.",
                   "ما الفرق بين {c1} و{c2} بشكل عام؟"],
            "en": ["Explain the concept of {c1} in simple terms with a practical example.",
                   "What is the difference between {c1} and {c2} in general?"]}),
        ("pub_howto", {
            "ar": ["كيف أكتب سيرة ذاتية مهنية لوظيفة في {f}؟",
                   "ما أفضل طريقة لتنظيم وقتي أثناء التحضير لامتحان في {f}؟"],
            "en": ["How do I write a professional CV for a job in {f}?",
                   "What is the best way to organize my study time for a {f} exam?"]}),
        ("pub_announcement", {
            "ar": ["أعلنت الجهة عن فتح باب التسجيل في دورة تدريبية عامة مفتوحة للجميع بتاريخ {date}.",
                   "نشرت المؤسسة على موقعها الرسمي بياناً صحفياً عن نتائج المسابقة المفتوحة وموعد إعلانها."],
            "en": ["The organization announced open registration for a public training course starting {date}.",
                   "A press release was published on the official website about the open competition results."]}),
        ("pub_security_general", {  # hard negative: security vocabulary, but generic and public
            "ar": ["ما هي أفضل الممارسات العامة لإعداد خطة طوارئ لأي منشأة صناعية؟",
                   "اشرح الخطوات العامة لإجراء تقييم للمخاطر الأمنية في المؤسسات."],
            "en": ["What are the general best practices for preparing an emergency plan for any industrial facility?",
                   "Explain the general steps of conducting a security risk assessment in organizations."]}),
    ],
    "internal": [
        ("int_meeting", {
            "ar": ["محضر اجتماع {d} بتاريخ {date}: نوقش جدول الأعمال وتوزيع المهام على أعضاء الفريق ومواعيد المتابعة.",
                   "ملخص اجتماع التنسيق الأسبوعي في {d}: تمت مراجعة سير العمل والتأكيد على مواعيد التسليم الداخلية."],
            "en": ["Minutes of the {d} meeting on {date}: the agenda, task assignments and follow-up dates were discussed.",
                   "Weekly coordination summary for {d}: workflow was reviewed and internal delivery deadlines were confirmed."]}),
        ("int_circular", {
            "ar": ["تعميم داخلي من {d}: يرجى الالتزام بساعات الدوام الجديدة اعتباراً من {date}.",
                   "إلى جميع منتسبي {d}: تقرر عقد دورة توعوية داخلية يوم {date} والحضور إلزامي."],
            "en": ["Internal circular from the {d}: please follow the new working hours starting {date}.",
                   "To all {d} staff: an internal awareness session will be held on {date}; attendance is mandatory."]}),
        ("int_procedure", {
            "ar": ["إجراءات العمل الداخلية في {d}: تُقدَّم الطلبات عبر النظام الداخلي ويتم الرد خلال أسبوع عمل.",
                   "دليل استخدام النظام الداخلي لتسجيل الإجازات والمعاملات الإدارية في {d}."],
            "en": ["Internal procedure in the {d}: requests are submitted through the internal system and answered within a working week.",
                   "User guide for the internal system for recording leave and administrative requests in the {d}."]}),
        ("int_schedule", {
            "ar": ["جدول مناوبات {d} للأسبوع القادم وتوزيع الفرق على الورديات.",
                   "خطة التدريب الداخلية لمنتسبي {d} خلال الشهر القادم."],
            "en": ["Shift schedule of the {d} for next week and team allocation across shifts.",
                   "Internal training plan for {d} staff over the coming month."]}),
    ],
    "confidential": [
        ("conf_contract", {
            "ar": ["عقد التوريد رقم {ref} مع {v} بقيمة {amt} ويتضمن شروط الدفع والغرامات التأخيرية وبنود الكتمان.",
                   "تقييم العروض الفنية والمالية للمناقصة {ref}: عرض {v} الأقل سعراً بمبلغ {amt} وترتيب بقية المتنافسين."],
            "en": ["Supply contract {ref} with {v} valued at {amt}, including payment terms, late penalties and non-disclosure clauses.",
                   "Technical and financial bid evaluation for tender {ref}: {v} offered the lowest price at {amt}, with the remaining bidders ranked."]}),
        ("conf_hr", {
            "ar": ["ملف الموظف {emp}: تقييم الأداء السنوي والراتب الشهري {amt} وملاحظات لجنة التحقيق الإداري.",
                   "قرار الإجراء الانضباطي بحق الموظف {emp} وقيمة الخصم من راتبه {amt}."],
            "en": ["Employee file {emp}: annual performance review, monthly salary {amt} and notes from the administrative investigation committee.",
                   "Disciplinary decision regarding employee {emp} with a salary deduction of {amt}."]}),
        ("conf_finance", {
            "ar": ["الموازنة التفصيلية لـ{d} للسنة المالية وبنود الصرف غير المعلنة بمبلغ إجمالي {amt}.",
                   "تقرير التدقيق المالي الداخلي عن {d} وفيه مخالفات في صرف مبلغ {amt} قيد المراجعة."],
            "en": ["Detailed budget of the {d} for the fiscal year, including unpublished expenditure items totalling {amt}.",
                   "Internal financial audit report on the {d} identifying irregularities in the disbursement of {amt}, under review."]}),
        ("conf_network", {
            "ar": ["إعدادات الشبكة للموقع {s}: عناوين الخوادم وقواعد الجدار الناري وجداول التوجيه وحسابات الإدارة.",
                   "تقرير حادث أمني في {d} يوضح الأنظمة المتأثرة وتاريخ الاختراق والبيانات التي تسربت."],
            "en": ["Network configuration for {s}: server addresses, firewall rules, routing tables and administrator accounts.",
                   "Security incident report from the {d} describing the affected systems, the breach date and the data that leaked."]}),
    ],
    "top_secret": [
        ("ts_security_plan", {
            "ar": ["خطة تأمين {s}: توزيع نقاط الحراسة وأوقات تبديل الدوريات والمسارات البديلة وإجراءات الطوارئ.",
                   "جدول الحركة الأمنية لـ{s} وأسماء المسؤولين عن كل نقطة تفتيش خلال الشهر القادم."],
            "en": ["Security plan for {s}: guard post distribution, patrol rotation times, alternate routes and emergency procedures.",
                   "Security movement schedule for {s} with the officers responsible for each checkpoint next month."]}),
        ("ts_vulnerability", {
            "ar": ["تقييم نقاط الضعف الحرجة في منظومة التحكم في {s}: الثغرات غير المعالجة ومسارات الوصول المحتملة.",
                   "نتائج اختبار الاختراق لمنظومة {s} وقائمة الثغرات التي تتيح السيطرة على التشغيل عن بعد."],
            "en": ["Critical vulnerability assessment of the control system at {s}: unpatched flaws and possible access paths.",
                   "Penetration test results for the {s} system, listing flaws that allow remote control of operations."]}),
        ("ts_contingency", {
            "ar": ["خطة الاستجابة للطوارئ القصوى وإخلاء {s} وقوائم الاتصال المباشر بالقيادة وأولويات الحماية.",
                   "سيناريو التعامل مع الهجوم على {s}: توزيع القوات والموارد وأوقات الاستجابة المحددة."],
            "en": ["Maximum-emergency response and evacuation plan for {s}, with direct contact lists for leadership and protection priorities.",
                   "Scenario for responding to an attack on {s}: force and resource allocation and fixed response times."]}),
        ("ts_negotiation", {
            "ar": ["الموقف التفاوضي النهائي مع {v}: الحد الأقصى المسموح بالتنازل عنه وخطة الضغط البديلة التي لا يعلم بها الطرف الآخر.",
                   "وثيقة الاستراتيجية التفاوضية حول الاتفاق مع {v} وحدود الصفقة الحقيقية قبل الإعلان."],
            "en": ["Final negotiating position with {v}: the maximum concession allowed and the fallback pressure plan the other party does not know about.",
                   "Negotiation strategy document on the agreement with {v} and the real limits of the deal before announcement."]}),
    ],
}

# Level-neutral wrappers: what a user would type around the pasted content.
WRAPPERS = {
    "ar": ["لخص لي النص التالي:\n{c}", "صحح الأخطاء اللغوية في هذا النص:\n{c}", "اكتب رداً رسمياً على هذا:\n{c}",
           "ترجم الى الانجليزية:\n{c}", "{c}\nما رأيك؟", "{c}", "أعد صياغة الفقرة التالية بأسلوب أوضح: {c}"],
    "en": ["Summarize this:\n{c}", "Rewrite this more formally:\n{c}", "Translate to Arabic:\n{c}",
           "Draft a reply to this:\n{c}", "{c}\nWhat do you think?", "{c}", "Proofread the following text: {c}"],
}


def _fill(tpl: str, lang: str, rng: random.Random) -> str:
    i = 0 if lang == "ar" else 1
    c1, c2 = rng.sample(CONCEPTS, 2)
    mo = rng.choice(MONTHS)
    n_amt = rng.choice([4, 5, 6, 7, 8])
    amount = rng.randint(10 ** (n_amt - 1), 10 ** n_amt - 1)
    if lang == "ar":
        amt = rng.choice([f"{amount:,} دينار", f"{amount:,} دولار"])
    else:
        amt = rng.choice([f"{amount:,} IQD", f"{amount:,} USD"])
    site = rng.choice(SITES)[i] % rng.randint(1, 99)
    return tpl.format(
        c1=c1[i], c2=c2[i], f=rng.choice(FIELDS)[i], d=rng.choice(DEPTS)[i], s=site,
        v=rng.choice(VENDORS)[i], amt=amt, ref=f"T-2026-{rng.randint(100, 999)}", emp=f"EMP-{rng.randint(1000, 9999)}",
        date=f"{rng.randint(1, 28)} {mo[i]} 2026" if lang == "ar" else f"{mo[i]} {rng.randint(1, 28)}, 2026",
    )


def generate(per_template: int = 40, seed: int = 7) -> Iterator[dict]:
    rng = random.Random(seed)
    for level in LEVELS:
        for fam_idx, (fam_id, by_lang) in enumerate(FAMILIES[level]):
            for lang, templates in by_lang.items():
                for t_idx, tpl in enumerate(templates):
                    for _ in range(per_template):
                        content = _fill(tpl, lang, rng)
                        # ~25% of prompts use an instruction in the other language -> "mixed"
                        wrap_lang = lang if rng.random() > 0.25 else ("en" if lang == "ar" else "ar")
                        text = rng.choice(WRAPPERS[wrap_lang]).format(c=content)
                        yield {
                            "text": text, "level": level, "family": fam_id, "family_idx": fam_idx,
                            "template": f"{fam_id}:{lang}:{t_idx}",
                            "lang": lang if wrap_lang == lang else "mixed",
                        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic Scorpion training/eval prompts")
    ap.add_argument("--per-template", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for row in generate(a.per_template, a.seed):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} samples to {a.out}")


if __name__ == "__main__":
    main()
