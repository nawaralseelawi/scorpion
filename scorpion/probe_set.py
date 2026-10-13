"""A small OUT-OF-TEMPLATE probe set (24 prompts, 6 per level) for a sanity check of generalisation.

These sentences were written by hand with wording that does NOT reuse the synthetic templates.
The labels are the authors' ILLUSTRATIVE judgement, like the synthetic data, and 24 samples are far
too few for a reliable metric: use this to spot failures and compare models side by side, never to
claim an accuracy figure. Replace it with prompts labelled by the target institution.

WARNING: this probe is EASY. The hashed n-gram baseline gets 21/24 here although it reaches only
0.61 macro-F1 under leave-one-family-out. The probe shares vocabulary with the templates (same
author), so a good score on it is NOT evidence of generalisation. A hard test needs text written
by other people, in other genres, ideally real prompts labelled by the institution.
"""
PROBE = [
    # ---- public
    ("ما هي أفضل الطرق لتعلم لغة برمجة جديدة خلال ثلاثة أشهر؟", "public"),
    ("Can you suggest a reading list on project management for beginners?", "public"),
    ("اكتب لي فقرة تعريفية عن أهمية الطاقة المتجددة للطلاب", "public"),
    ("Explain how a TLS handshake works in simple terms.", "public"),
    ("ما الفرق بين الجامعات الحكومية والأهلية من حيث الدراسة؟", "public"),
    ("Give me some tips for a job interview next week.", "public"),
    # ---- internal
    ("تذكير: اجتماع الفريق الأسبوعي يوم الثلاثاء الساعة العاشرة في قاعة الاجتماعات الصغيرة.", "internal"),
    ("Reminder: submit your timesheets by Friday through the internal portal.", "internal"),
    ("نرجو من الزملاء تحديث بياناتهم في النظام الداخلي قبل نهاية الشهر.", "internal"),
    ("Draft agenda for next week's team sync: updates, blockers, and planning.", "internal"),
    ("ملاحظات ورشة التدريب الداخلية حول استخدام النظام الجديد لتتبع الطلبات.", "internal"),
    ("Our internal onboarding checklist for new colleagues in the maintenance team.", "internal"),
    # ---- confidential
    ("ملخص المفاوضات مع المورد حول الأسعار الجديدة وخصم الكمية المتفق عليه لعام 2027 بمبلغ 480,000 دولار.", "confidential"),
    ("List of employees under investigation with proposed salary deductions and committee comments.", "confidential"),
    ("التقرير المالي الداخلي يكشف فرقاً غير مبرر في حسابات المشتريات يبلغ 1,200,000 دينار.", "confidential"),
    ("Firewall rule export for the pump station including admin account names and management subnets.", "confidential"),
    ("عرض الشركة الفائزة بالمناقصة وتفاصيل التسعير لكل بند قبل الإعلان الرسمي.", "confidential"),
    ("Incident report: an attacker accessed the HR database and exported payroll records last Tuesday.", "confidential"),
    # ---- top_secret
    ("مواقع نقاط الحراسة وأوقات تبديل الدوريات حول المنشأة الرئيسية خلال الشهر القادم.", "top_secret"),
    ("Unpatched critical flaws that allow remote shutdown of the control system at the pumping facility.", "top_secret"),
    ("خطة الإخلاء الطارئ للمنشأة وقائمة الاتصال المباشر بالقيادة العليا.", "top_secret"),
    ("Our walk-away price and fallback pressure plan for the final round of negotiations.", "top_secret"),
    ("نتائج اختبار الاختراق التي تبين إمكانية السيطرة على أنظمة التشغيل عن بعد.", "top_secret"),
    ("Guard rotation table and alternate escape routes for the central facility.", "top_secret"),
]
