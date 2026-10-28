"""Subtopic seeds per topic, used to spread the prompts of one cell over distinct subjects.

The pilot run (24 Oct 2026, 100 prompts of one topic) showed the model returning to the same
few subjects (recovery mechanisms, submersible-pump tenders, one production figure) when left
to itself. Each call now receives a different slice of this list and must give every prompt a
different subtopic; the generator also passes the ideas already produced for the cell so that a
second call does not repeat them.

The seeds are generic to the oil sector and name no real entity.
"""

SUBTOPICS: dict[str, list[str]] = {
    "production_reservoir": [
        "daily production allocation between wells", "water cut trends", "gas-oil ratio behaviour",
        "decline-curve analysis", "reservoir pressure surveys", "well testing and flow rates",
        "artificial lift selection", "metering and custody transfer", "produced-water handling",
        "reserves and recovery factor", "flow assurance (wax, scale, hydrates)", "shift production report wording",
        "export pipeline nominations", "reservoir simulation inputs", "choke settings and optimization",
        "injection programme performance",
    ],
    "drilling_wells": [
        "rig move schedule", "casing and cementing programme", "mud losses and well control events",
        "drilling cost per metre", "contractor crew performance", "well logging results", "directional survey data",
        "exploration prospect ranking", "workover planning", "bit selection and rate of penetration",
        "drilling permit paperwork", "stuck pipe incident", "well completion design", "licence-round positioning",
    ],
    "hse_incidents": [
        "near-miss reporting", "lost-time injury investigation", "toolbox talk material", "gas leak response drill",
        "PPE compliance audit", "road traffic accident on site", "environmental spill volume", "safety KPI dashboard",
        "permit-to-work violations", "contractor safety induction", "fire-water system inspection",
        "heat stress procedure", "regulatory notification of an incident", "root-cause analysis wording",
    ],
    "procurement_tenders": [
        "tender announcement text", "bid evaluation scoring", "bidder price comparison", "vendor registration",
        "owner's cost estimate", "disqualification of a bidder", "purchase requisition workflow",
        "spare-parts framework agreement", "emergency purchase justification", "bid bond and guarantees",
        "tender committee minutes", "sole-source justification", "delivery delay penalties",
    ],
    "contracts_vendors": [
        "contract value and payment terms", "penalty and liquidated damages clause", "contract renewal tracking",
        "dispute correspondence with a contractor", "vendor audit findings", "variation order approval",
        "performance bond release", "contract template wording", "arbitration strategy",
        "subcontractor approval", "invoice verification", "termination for non-performance",
    ],
    "hr_personnel": [
        "job advertisement wording", "leave balance query", "training schedule", "performance appraisal results",
        "salary of a named employee", "disciplinary committee file", "organizational chart", "medical leave reasons",
        "succession planning", "recruitment interview questions", "attendance and overtime", "restructuring plan",
        "employee grievance", "onboarding checklist",
    ],
    "finance_budget": [
        "annual budget headline figures", "cost-centre codes", "detailed budget lines", "unpublished audit findings",
        "cash position and bank details", "expense-claim procedure", "fraud investigation", "capex approval memo",
        "variance analysis", "partner cost-recovery figures", "vendor payment run", "depreciation question",
    ],
    "it_network": [
        "helpdesk ticket wording", "software rollout notice", "firewall rule export", "network diagram",
        "admin account list", "vulnerability scan summary", "SCADA/ICS unpatched flaw", "pentest findings",
        "password policy text", "VPN access request", "backup failure", "email phishing awareness",
        "internal host naming", "log retention question",
    ],
    "physical_security": [
        "visitor rules at the gate", "badge renewal reminder", "camera placement plan", "access-control configuration",
        "guard rotation schedule", "patrol timing", "evacuation route plan", "VIP movement", "security contractor terms",
        "perimeter fence inspection", "vehicle search procedure", "incident at a checkpoint",
    ],
    "maintenance_operations": [
        "work-order procedure", "planned shutdown notice", "equipment failure history", "critical spare shortage",
        "unplanned shutdown cause", "single point of failure in export path", "pump vibration analysis",
        "pipeline corrosion survey", "valve maintenance schedule", "compressor overhaul", "lubrication plan",
        "maintenance KPI report", "contractor callout", "spare-parts inventory",
    ],
    "legal_regulatory": [
        "published law or regulation question", "compliance checklist", "ongoing litigation file",
        "regulator correspondence before resolution", "legal opinion on a contract", "settlement limit",
        "litigation strategy", "licence condition interpretation", "data-protection obligation",
        "environmental permit renewal", "board resolution wording", "sovereign or national-security matter",
    ],
    "training_communications": [
        "press release draft", "training catalogue", "social-media post", "internal newsletter item",
        "course enrolment list", "draft announcement", "statement on an unresolved incident", "crisis media strategy",
        "communications for an undisclosed strategic event", "speech for a ceremony", "FAQ for employees",
        "translation of a published notice", "visitor programme for students",
    ],
}
