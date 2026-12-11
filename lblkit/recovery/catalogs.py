"""Built-in requirement catalogs for recovery and resolution plans.

Each catalog is a dict:

    {
      "id": "us-165d-public",
      "title": "...",
      "source": "citation",
      "url": "where the text was read",
      "retrieved": "YYYY-MM-DD",
      "plan_type": "resolution" | "recovery",
      "requirements": [
         {"id": "243.11(c)(2)(i)", "text": "<requirement text>", "facet": "material_entities",
          "core": [["material entit", "legal entit"]],          # every group must be hit for "covered"
          "detail": [["n.a.", "llc", "inc", "bank"], ...]}     # half of these needed for "covered"
      ]
    }

`core` and `detail` are lists of term groups. A group is hit when any of its terms occurs
in the evidence text (lower case, matched at a word start, so "material entit" hits
"material entities"). Requirement texts are quoted from the public-domain / reusable
legal texts named in `source`; anchors are this module's own.

Catalogs can also be loaded from a JSON file with the same shape (see `load_catalog`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- US: 12 CFR 243.11(c)

US_165D_PUBLIC: dict[str, Any] = {
    "id": "us-165d-public",
    "title": "US 165(d) resolution plan: public section of a full or targeted plan",
    "source": "12 CFR 243.11(c)(2) (Federal Reserve, Regulation QQ); identical in 12 CFR 381.11(c)(2) (FDIC)",
    "url": "https://www.law.cornell.edu/cfr/text/12/243.11",
    "retrieved": "2026-12-11",
    "plan_type": "resolution",
    "requirements": [
        {"id": "243.11(c)(2)(i)", "facet": "material_entities",
         "text": "The names of material entities.",
         "core": [["material entit", "material legal entit", "mes "]],
         "detail": [["n.a.", "llc", "inc.", "ltd", "limited", "plc", "corporation", "bank"], ["subsidiar", "branch", "holding company", "parent"]]},
        {"id": "243.11(c)(2)(ii)", "facet": "critical_operations",
         "text": "A description of core business lines.",
         "core": [["core business line", "business line", "business segment", "reportable segment", "lines of business", "line of business"]],
         "detail": [["consumer", "commercial", "retail", "wealth", "asset management", "investment bank", "markets", "card", "treasury", "custody", "lending"], ["revenue", "clients", "customers", "products", "services"]]},
        {"id": "243.11(c)(2)(iii)", "facet": "financials",
         "text": "Consolidated or segment financial information regarding assets, liabilities, capital and major funding sources.",
         "core": [["total assets", "assets"], ["liabilities"], ["capital", "equity"]],
         "detail": [["funding source", "sources of funding", "deposits", "long-term debt", "borrowings", "funding"], ["balance sheet", "consolidated", "segment"], ["billion", "million", "$"]]},
        {"id": "243.11(c)(2)(iv)", "facet": "derivatives_trading",
         "text": "A description of derivative activities and hedging activities.",
         "core": [["derivative"], ["hedge", "hedging"]],
         "detail": [["interest rate", "foreign exchange", "credit", "notional", "swap", "futures", "options"], ["counterpart", "clearing", "collateral", "netting", "risk management"]]},
        {"id": "243.11(c)(2)(v)", "facet": "fmu_access",
         "text": "A list of memberships in material payment, clearing and settlement systems.",
         "core": [["payment", "clearing", "settlement"], ["member", "fmu", "financial market utilit", "financial market infrastructure", "system"]],
         "detail": [["fedwire", "chips", "dtc", "dtcc", "nscc", "ficc", "cls", "swift", "lch", "cme", "ice", "occ", "euroclear", "clearstream", "visa", "mastercard", "ach"]]},
        {"id": "243.11(c)(2)(vi)", "facet": "foreign_operations",
         "text": "A description of foreign operations.",
         "core": [["foreign", "international", "outside the united states", "non-u.s", "global", "overseas"]],
         "detail": [["branch", "subsidiar", "office"], ["london", "united kingdom", "uk", "europe", "asia", "canada", "jurisdiction", "countr"]]},
        {"id": "243.11(c)(2)(vii)", "facet": "supervisors",
         "text": "The identities of material supervisory authorities.",
         "core": [["supervis", "regulator", "regulated by", "authorit"]],
         "detail": [["federal reserve", "fdic", "occ", "comptroller", "sec", "securities and exchange", "cftc", "finra", "pra", "fca", "ecb", "state"]]},
        {"id": "243.11(c)(2)(viii)", "facet": "officers",
         "text": "The identities of the principal officers.",
         "core": [["principal officer", "executive officer", "officers", "chief executive", "management team", "executive committee", "operating committee"]],
         "detail": [["chief executive officer", "ceo"], ["chief financial officer", "cfo"], ["chief risk officer", "general counsel", "chief operating officer", "president"]]},
        {"id": "243.11(c)(2)(ix)", "facet": "governance",
         "text": "A description of the corporate governance structure and processes related to resolution planning.",
         "core": [["governance", "board", "committee", "oversight"], ["resolution plan", "resolution planning", "recovery and resolution"]],
         "detail": [["board of directors", "board"], ["approv", "review"], ["senior management", "executive", "officer", "office"], ["risk committee", "audit", "policy", "procedure", "internal control"]]},
        {"id": "243.11(c)(2)(x)", "facet": "mis",
         "text": "A description of material management information systems.",
         "core": [["management information", "mis", "information system", "information technology", "systems and applications"]],
         "detail": [["data", "reporting", "report"], ["risk management", "accounting", "finance", "regulatory reporting"], ["capabilit", "timely"]]},
        {"id": "243.11(c)(2)(xi)", "facet": "resolution_strategy",
         "text": "A description, at a high level, of the covered company's resolution strategy, covering such items as the range of potential purchasers of the covered company, its material entities, and its core business lines.",
         "core": [["resolution strategy", "strategy", "single point of entry", "multiple point of entry", "spoe", "mpoe"]],
         "detail": [["bankruptcy", "chapter 11", "receivership", "fdia", "federal deposit insurance act", "bridge"], ["purchaser", "buyer", "sale", "divest", "acquir"], ["wind down", "wind-down", "solvent wind", "recapitali"]]},
    ],
}

# --------------------------------------------------------------------------- US: 12 CFR 243.5 (full plan)

def _g(*terms: str) -> list[str]:
    return list(terms)


US_165D_FULL: dict[str, Any] = {
    "id": "us-165d-full",
    "title": "US 165(d) full resolution plan: informational content",
    "source": "12 CFR 243.5 (Federal Reserve, Regulation QQ); identical in 12 CFR 381.5 (FDIC)",
    "url": "https://www.law.cornell.edu/cfr/text/12/243.5",
    "retrieved": "2026-12-11",
    "plan_type": "resolution",
    "requirements": [
        {"id": "243.5(b)(1)", "facet": "resolution_strategy",
         "text": "The key elements of the covered company's strategic plan for rapid and orderly resolution in the event of material financial distress at or failure of the covered company.",
         "core": [_g("resolution strategy", "strategic plan", "single point of entry", "multiple point of entry", "strategy")], "detail": [_g("rapid and orderly", "orderly resolution", "orderly"), _g("material financial distress", "failure", "fail")]},
        {"id": "243.5(b)(2)", "facet": "material_changes",
         "text": "A description of each material change experienced by the covered company since the filing of the covered company's previously submitted resolution plan (or affirmation that no such material change has occurred).",
         "core": [_g("material change", "changes since", "since the 20", "since our 20", "since the last", "since the prior", "previous plan", "prior plan", "previously submitted")], "detail": [_g("acquisition", "divest", "reorganiz", "restructur", "simplif", "no material change")]},
        {"id": "243.5(b)(3)", "facet": "material_changes",
         "text": "Changes to the covered company's previously submitted resolution plan resulting from any change in law or regulation, guidance or feedback from the Board and the Corporation, or material change.",
         "core": [_g("guidance", "feedback", "change in law", "regulatory change", "agencies")], "detail": [_g("previous", "prior", "last", "2021", "2023", "2024"), _g("plan")]},
        {"id": "243.5(b)(4)", "facet": "material_changes",
         "text": "Any actions taken by the covered company since filing of the previous resolution plan to improve the effectiveness of the covered company's resolution plan or remediate or otherwise mitigate any material weaknesses or impediments to effective and timely execution of the resolution plan.",
         "core": [_g("remediat", "enhance", "improve", "strengthen", "shortcoming", "deficienc", "weakness")], "detail": [_g("capabilit", "resolvability", "impediment", "effectiveness")]},
        {"id": "243.5(c)(1)(i)", "facet": "resolution_strategy",
         "text": "Key assumptions and supporting analysis underlying the covered company's resolution plan, including any assumptions made concerning the economic or financial conditions that would be present at the time the covered company sought to implement such plan.",
         "core": [_g("assum")], "detail": [_g("economic", "financial conditions", "scenario", "severely adverse", "stress")]},
        {"id": "243.5(c)(1)(ii)", "facet": "resolution_strategy",
         "text": "Range of specific actions to be taken by the covered company to facilitate a rapid and orderly resolution of the covered company, its material entities, and its identified critical operations and core business lines.",
         "core": [_g("action", "step")], "detail": [_g("material entit"), _g("critical operation", "core business line")]},
        {"id": "243.5(c)(1)(iii)", "facet": "capital_liquidity",
         "text": "Funding, liquidity and capital needs of, and resources available to, the covered company and its material entities, mapped to its identified critical operations and core business lines, in the ordinary course of business and in the event of material financial distress at or failure of the covered company.",
         "core": [_g("liquidity", "funding"), _g("capital")], "detail": [_g("rlen", "rlap", "rcen", "rcap", "hqla", "tlac", "resources", "needs")]},
        {"id": "243.5(c)(1)(iv)", "facet": "operational_continuity",
         "text": "Covered company's strategy for maintaining operations of, and funding for, the covered company and its material entities, mapped to its identified critical operations and core business lines.",
         "core": [_g("maintain", "continuity", "continue"), _g("operation", "funding")], "detail": [_g("material entit", "critical operation", "core business line")]},
        {"id": "243.5(c)(1)(v)", "facet": "resolution_strategy",
         "text": "Covered company's strategy in the event of a failure or discontinuation of a material entity, core business line or identified critical operation, and the actions that will be taken to prevent or mitigate any adverse effects of such failure or discontinuation on the financial stability of the United States.",
         "core": [_g("failure", "discontinu", "wind down", "wind-down")], "detail": [_g("financial stability", "systemic"), _g("mitigat", "prevent", "minimi")]},
        {"id": "243.5(c)(1)(vi)", "facet": "resolution_strategy",
         "text": "Covered company's strategy for ensuring that any insured depository institution subsidiary will be adequately protected from risks arising from the activities of any nonbank subsidiaries.",
         "core": [_g("insured depository", "idi", "bank subsidiar"), _g("nonbank", "non-bank", "affiliate")], "detail": [_g("protect", "ring-fenc", "insulat", "23a", "23b")]},
        {"id": "243.5(c)(2)", "facet": "resolution_strategy",
         "text": "Identify the time period(s) the covered company expects would be needed to successfully execute each material aspect and step of the covered company's plan.",
         "core": [_g("timeline", "time period", "timeframe", "time frame", "days", "weeks", "months")], "detail": [_g("execut", "step", "phase", "stage")]},
        {"id": "243.5(c)(3)", "facet": "resolution_strategy",
         "text": "Identify and describe any potential material weaknesses or impediments to effective and timely execution of the covered company's plan.",
         "core": [_g("impediment", "obstacle", "weakness", "challenge", "barrier")], "detail": [_g("execution", "timely", "effective")]},
        {"id": "243.5(c)(4)", "facet": "preparatory_measures",
         "text": "Discuss the actions and steps the covered company has taken or proposes to take to remediate or otherwise mitigate the weaknesses or impediments identified, including a timeline for the remedial or other mitigatory action.",
         "core": [_g("remediat", "mitigat", "address")], "detail": [_g("timeline", "completed", "by 20", "target date"), _g("impediment", "weakness")]},
        {"id": "243.5(c)(5)(i)", "facet": "resolution_strategy",
         "text": "Processes for determining the current market values and marketability of the core business lines, identified critical operations, and material asset holdings of the covered company.",
         "core": [_g("valuation", "market value", "marketability", "value")], "detail": [_g("process", "method"), _g("core business line", "critical operation", "asset")]},
        {"id": "243.5(c)(5)(ii)", "facet": "resolution_strategy",
         "text": "Processes for assessing the feasibility of the covered company's plans (including timeframes) for executing any sales, divestitures, restructurings, recapitalizations, or other similar actions contemplated in the resolution plan.",
         "core": [_g("sale", "divest", "restructur", "recapitali")], "detail": [_g("feasib", "assess"), _g("timeframe", "timeline", "time frame")]},
        {"id": "243.5(c)(5)(iii)", "facet": "resolution_strategy",
         "text": "Processes for assessing the impact of any sales, divestitures, restructurings, recapitalizations, or other similar actions on the value, funding, and operations of the covered company, its material entities, identified critical operations and core business lines.",
         "core": [_g("impact", "effect"), _g("sale", "divest", "restructur", "recapitali")], "detail": [_g("value", "funding", "operations")]},
        {"id": "243.5(d)(1)", "facet": "governance",
         "text": "How resolution planning is integrated into the corporate governance structure and processes; policies, procedures and internal controls governing preparation and approval of the plan; the senior management official primarily responsible; and the nature, extent and frequency of reporting to senior executive officers and the board of directors.",
         "core": [_g("governance", "board", "committee"), _g("resolution plan", "resolution planning")], "detail": [_g("approv"), _g("policy", "policies", "procedure", "internal control"), _g("responsib", "accountable", "head of", "officer"), _g("report", "frequen", "quarterly", "annual")]},
        {"id": "243.5(d)(2)", "facet": "preparatory_measures",
         "text": "The nature, extent, and results of any contingency planning or similar exercise conducted since the most recently filed resolution plan to assess the viability of or improve the resolution plan.",
         "core": [_g("exercise", "simulation", "dry run", "fire drill", "testing", "test", "tabletop", "war game")], "detail": [_g("result", "lesson", "finding"), _g("since", "conducted", "performed")]},
        {"id": "243.5(d)(3)", "facet": "governance",
         "text": "The relevant risk measures used to report credit risk exposures internally to senior management and the board of directors, and externally to investors or the appropriate Federal regulator.",
         "core": [_g("credit risk", "credit exposure")], "detail": [_g("risk measure", "metric", "limit"), _g("board", "senior management", "investor", "regulator")]},
        {"id": "243.5(e)(1)", "facet": "material_entities",
         "text": "A detailed description of the organizational structure, including a hierarchical list of all material entities and a mapping of identified critical operations and core business lines to material entities.",
         "core": [_g("material entit", "legal entit", "organizational structure", "organisational structure", "legal structure")], "detail": [_g("map", "align"), _g("critical operation", "core business line"), _g("owned", "subsidiar", "hold")]},
        {"id": "243.5(e)(2)", "facet": "financials",
         "text": "An unconsolidated balance sheet for the covered company and a consolidating schedule for all material entities subject to consolidation.",
         "core": [_g("balance sheet", "consolidating", "unconsolidated", "parent company only")], "detail": [_g("assets"), _g("liabilities")]},
        {"id": "243.5(e)(3)", "facet": "financials",
         "text": "A description of the material components of liabilities, separately identifying types and amounts of short-term and long-term liabilities, secured and unsecured liabilities, and subordinated liabilities.",
         "core": [_g("liabilit")], "detail": [_g("short-term", "long-term"), _g("secured", "unsecured"), _g("subordinated")]},
        {"id": "243.5(e)(4)", "facet": "financials",
         "text": "Processes used to determine to whom the covered company has pledged collateral, who holds it, and the jurisdiction where it is located and where the security interest is enforceable.",
         "core": [_g("collateral", "pledg")], "detail": [_g("jurisdiction", "location", "custod")]},
        {"id": "243.5(e)(5)", "facet": "financials",
         "text": "Any material off-balance sheet exposures (including guarantees and contractual obligations), with a mapping to identified critical operations and core business lines.",
         "core": [_g("off-balance", "off balance", "guarantee", "commitment", "contractual obligation")], "detail": [_g("exposure"), _g("critical operation", "core business line")]},
        {"id": "243.5(e)(6)-(8)", "facet": "derivatives_trading",
         "text": "Booking practices for trading and derivatives activities, material hedges mapped to legal entity, and hedging strategies.",
         "core": [_g("derivative", "trading"), _g("hedge", "hedging", "booking")], "detail": [_g("legal entit", "booking model", "booked"), _g("strateg")]},
        {"id": "243.5(e)(9)-(11)", "facet": "interconnections",
         "text": "The process to establish exposure limits; major counterparties and interconnections with them; and whether the failure of each major counterparty would likely result in material financial distress.",
         "core": [_g("counterpart")], "detail": [_g("limit", "exposure"), _g("interconnect", "interdepend", "concentration")]},
        {"id": "243.5(e)(12)", "facet": "fmu_access",
         "text": "Each trading, payment, clearing, or settlement system of which the covered company is a member and on which it conducts a material number or value of trades or transactions, mapped to material entities, critical operations and core business lines.",
         "core": [_g("payment", "clearing", "settlement"), _g("member", "fmu", "financial market utilit", "infrastructure", "system")], "detail": [_g("fedwire", "chips", "dtc", "nscc", "ficc", "cls", "swift", "lch", "cme", "ice", "euroclear", "clearstream")]},
        {"id": "243.5(f)", "facet": "mis",
         "text": "Inventory and description of key management information systems and applications, mapping to material entities, key internal reports, process for regulator access, and an analysis of MIS capabilities and gaps.",
         "core": [_g("management information", "mis", "information system", "systems and applications", "information technology")], "detail": [_g("inventor", "application"), _g("report"), _g("capabilit", "gap", "data"), _g("access")]},
        {"id": "243.5(g)", "facet": "interconnections",
         "text": "Interconnections and interdependencies among the covered company, its material entities, critical operations and core business lines, including shared personnel, facilities or systems; capital, funding or liquidity arrangements; credit exposures; cross-guarantees and cross-default provisions; risk transfers; and service level agreements.",
         "core": [_g("interconnect", "interdepend", "inter-affiliate", "intercompany", "intra-group", "intragroup")], "detail": [_g("shared service", "personnel", "facilit", "systems"), _g("service level agreement", "sla", "service agreement"), _g("guarantee", "cross-default", "netting"), _g("funding", "liquidity", "capital")]},
        {"id": "243.5(h)", "facet": "supervisors",
         "text": "Federal, state or foreign agencies with supervisory authority over the covered company and its material entities, foreign authorities responsible for resolving foreign-based material entities, and contact information.",
         "core": [_g("supervis", "regulator", "authorit")], "detail": [_g("federal reserve", "fdic", "occ", "sec", "cftc", "pra", "fca", "ecb", "state"), _g("foreign", "resolution authorit"), _g("contact")]},
    ],
}

# --------------------------------------------------------------------------- EU: BRRD Annex Section A

EU_BRRD_ANNEX_A: dict[str, Any] = {
    "id": "eu-brrd-annex-a",
    "title": "EU BRRD: information to be included in recovery plans",
    "source": "Directive 2014/59/EU (BRRD), Annex, Section A (as adopted)",
    "url": "https://www.legislation.gov.uk/eudr/2014/59/annex/section/A/adopted",
    "retrieved": "2026-12-11",
    "plan_type": "recovery",
    "requirements": [
        {"id": "BRRD-A(1)", "facet": "summary", "text": "A summary of the key elements of the plan and a summary of overall recovery capacity.",
         "core": [_g("summary", "overview", "executive summary")], "detail": [_g("recovery capacity", "overall recovery capacity", "recovery capacity")]},
        {"id": "BRRD-A(2)", "facet": "material_changes", "text": "A summary of the material changes to the institution since the most recently filed recovery plan.",
         "core": [_g("material change", "changes since", "since the last", "since the previous", "previous plan", "prior plan", "previous version")], "detail": [_g("institution", "group", "plan")]},
        {"id": "BRRD-A(3)", "facet": "communication", "text": "A communication and disclosure plan outlining how the firm intends to manage any potentially negative market reactions.",
         "core": [_g("communication"), _g("disclosure", "market reaction", "stakeholder", "shareholder", "investor", "the public", "external communication", "counterpart")], "detail": [_g("negative market", "market reaction", "reputation"), _g("investor", "media", "staff", "depositor", "authorit")]},
        {"id": "BRRD-A(4)", "facet": "recovery_options", "text": "A range of capital and liquidity actions required to maintain or restore the viability and financial position of the institution.",
         "core": [_g("recovery option", "recovery action", "capital action", "liquidity action", "option")], "detail": [_g("capital"), _g("liquidity"), _g("viabilit", "restore", "financial position")]},
        {"id": "BRRD-A(5)", "facet": "recovery_options", "text": "An estimation of the timeframe for executing each material aspect of the plan.",
         "core": [_g("timeframe", "time frame", "timeline", "time to execut", "execution time", "implementation time", "days", "weeks", "months")], "detail": [_g("execut", "implement")]},
        {"id": "BRRD-A(6)", "facet": "recovery_options", "text": "A detailed description of any material impediment to the effective and timely execution of the plan, including consideration of impact on the rest of the group, customers and counterparties.",
         "core": [_g("impediment", "obstacle", "barrier")], "detail": [_g("group"), _g("customer", "client", "counterpart")]},
        {"id": "BRRD-A(7)", "facet": "critical_operations", "text": "Identification of critical functions.",
         "core": [_g("critical function", "critical operation")], "detail": [_g("identif"), _g("core business line")]},
        {"id": "BRRD-A(8)", "facet": "recovery_options", "text": "A detailed description of the processes for determining the value and marketability of the core business lines, operations and assets of the institution.",
         "core": [_g("valuation", "value", "marketability")], "detail": [_g("process", "method"), _g("core business line", "asset", "business")]},
        {"id": "BRRD-A(9)", "facet": "governance", "text": "A detailed description of how recovery planning is integrated into the corporate governance structure of the institution as well as the policies and procedures governing the approval of the recovery plan and identification of the persons in the organisation responsible for preparing and implementing the plan.",
         "core": [_g("governance", "board", "management body", "committee"), _g("recovery plan", "recovery planning")], "detail": [_g("approv"), _g("policy", "procedure"), _g("responsib", "owner", "accountable")]},
        {"id": "BRRD-A(10)", "facet": "recovery_options", "text": "Arrangements and measures to conserve or restore the institution's own funds.",
         "core": [_g("own funds", "capital")], "detail": [_g("restor", "conserv", "raise", "issue", "issuance", "issuing", "dividend", "retain")]},
        {"id": "BRRD-A(11)", "facet": "recovery_options", "text": "Arrangements and measures to ensure that the institution has adequate access to contingency funding sources, including potential liquidity sources, an assessment of available collateral and an assessment of the possibility to transfer liquidity across group entities and business lines.",
         "core": [_g("liquidity", "funding")], "detail": [_g("contingency funding", "liquidity source", "central bank"), _g("collateral"), _g("transfer", "intra-group", "intragroup", "across group")]},
        {"id": "BRRD-A(12)", "facet": "recovery_options", "text": "Arrangements and measures to reduce risk and leverage.",
         "core": [_g("reduc", "deleverag")], "detail": [_g("risk", "risk-weighted", "rwa"), _g("leverage")]},
        {"id": "BRRD-A(13)", "facet": "recovery_options", "text": "Arrangements and measures to restructure liabilities.",
         "core": [_g("liabilit")], "detail": [_g("restructur", "liability management", "exchange", "buy back", "buyback")]},
        {"id": "BRRD-A(14)", "facet": "recovery_options", "text": "Arrangements and measures to restructure business lines.",
         "core": [_g("business line", "business")], "detail": [_g("restructur", "sale", "divest", "dispos", "exit")]},
        {"id": "BRRD-A(15)", "facet": "fmu_access", "text": "Arrangements and measures necessary to maintain continuous access to financial markets infrastructures.",
         "core": [_g("financial market infrastructure", "fmi", "fmu", "clearing", "payment system", "settlement")], "detail": [_g("access", "continu", "maintain")]},
        {"id": "BRRD-A(16)", "facet": "operational_continuity", "text": "Arrangements and measures necessary to maintain the continuous functioning of the institution's operational processes, including infrastructure and IT services.",
         "core": [_g("operational continuity", "continuity of operations", "operational process", "business continuity", "operations")], "detail": [_g("it ", "information technology", "infrastructure", "systems"), _g("continu", "maintain")]},
        {"id": "BRRD-A(17)", "facet": "recovery_options", "text": "Preparatory arrangements to facilitate the sale of assets or business lines in a timeframe appropriate for the restoration of financial soundness.",
         "core": [_g("sale", "divest", "dispos")], "detail": [_g("prepar", "data room", "readiness"), _g("asset", "business line")]},
        {"id": "BRRD-A(18)", "facet": "recovery_options", "text": "Other management actions or strategies to restore financial soundness and the anticipated financial effect of those actions or strategies.",
         "core": [_g("action", "measure", "option", "strateg")], "detail": [_g("impact", "effect", "benefit", "bps", "basis point"), _g("restor", "financial soundness")]},
        {"id": "BRRD-A(19)", "facet": "preparatory_measures", "text": "Preparatory measures that the institution has taken or plans to take in order to facilitate the implementation of the recovery plan, including those necessary to enable the timely recapitalisation of the institution.",
         "core": [_g("preparatory", "prepar", "playbook", "readiness")], "detail": [_g("recapitali", "capital"), _g("implement", "facilitat")]},
        {"id": "BRRD-A(20)", "facet": "indicators", "text": "A framework of indicators which identifies the points at which appropriate actions referred to in the plan may be taken.",
         "core": [_g("indicator", "trigger", "threshold")], "detail": [_g("framework", "calibrat", "early warning"), _g("escalat", "action")]},
    ],
}

# --------------------------------------------------------------------------- EU: RTS 2016/1075 Arts 3-15

EU_RTS_2016_1075: dict[str, Any] = {
    "id": "eu-rts-2016-1075",
    "title": "EU RTS on the content of recovery plans (Articles 3 to 15)",
    "source": "Commission Delegated Regulation (EU) 2016/1075, Chapter I Section II",
    "url": "https://www.legislation.gov.uk/eur/2016/1075/chapter/I/section/II",
    "retrieved": "2026-12-11",
    "plan_type": "recovery",
    "requirements": [
        {"id": "RTS-Art4", "facet": "summary", "text": "Summary of the key elements of the recovery plan: governance, strategic analysis including overall recovery capacity, material changes since the previous version, communication and disclosure plan, preparatory measures.",
         "core": [_g("summary", "overview")], "detail": [_g("recovery capacity"), _g("governance"), _g("communication"), _g("preparatory"), _g("material change", "changes since")]},
        {"id": "RTS-Art5(1)", "facet": "governance", "text": "How the recovery plan was developed: role and function of persons responsible for preparing, implementing and updating each section; the person with overall responsibility for keeping it up to date and the update process; integration into corporate governance and risk management; group coordination of recovery options.",
         "core": [_g("responsib", "owner", "accountable"), _g("recovery plan")], "detail": [_g("updat", "maintain", "annual"), _g("risk management framework", "risk management"), _g("group", "subsidiar", "coordinat")]},
        {"id": "RTS-Art5(2)", "facet": "governance", "text": "Policies and procedures governing approval of the recovery plan, including whether it has been reviewed by internal audit, external auditor or risk committee, and confirmation that it was approved by the management body.",
         "core": [_g("approv")], "detail": [_g("management body", "board"), _g("internal audit", "external auditor", "risk committee", "review")]},
        {"id": "RTS-Art5(3)", "facet": "indicators", "text": "Conditions and procedures for timely implementation of recovery options: the internal escalation and decision-making process when indicators are met (roles, procedures, time limit for the decision, informing competent authorities), and a description of the indicators covering at least capital, liquidity, profitability and risk profile.",
         "core": [_g("escalat", "decision-making", "decision making"), _g("indicator", "trigger", "threshold")], "detail": [_g("competent authorit", "supervisor", "regulator", "notif", "inform"), _g("time limit", "within", "business day", "hours"), _g("capital"), _g("liquidity"), _g("profitab")]},
        {"id": "RTS-Art5(4)", "facet": "indicators", "text": "Consistency with the general risk management framework, including the early warning signals used in the regular risk management process.",
         "core": [_g("early warning", "ewi", "early-warning")], "detail": [_g("risk management", "risk appetite")]},
        {"id": "RTS-Art5(5)", "facet": "mis", "text": "Management information systems ensuring the information needed to implement recovery options is available for decision-making in stressed conditions in a reliable and timely way.",
         "core": [_g("management information", "mis", "information system", "data")], "detail": [_g("timely", "reliable", "stress"), _g("decision")]},
        {"id": "RTS-Art7", "facet": "material_entities", "text": "Description of the entities covered: business and risk strategy, business model, core business lines and critical functions and how they were identified, mapping to legal entities and branches, legal and financial structure, intra-group exposures, guarantees and support agreements, operational interconnectedness, and external interconnectedness.",
         "core": [_g("legal entit", "entit", "structure", "business model")], "detail": [_g("core business line"), _g("critical function"), _g("map"), _g("intra-group", "intragroup", "interconnect", "guarantee"), _g("counterpart", "third part", "external")]},
        {"id": "RTS-Art8", "facet": "recovery_options", "text": "A list of all recovery options and a description of each, designed to respond to financial stress scenarios, including extraordinary measures and measures that could be taken in the normal course of business.",
         "core": [_g("recovery option", "option")], "detail": [_g("list", "catalogue", "menu", "range"), _g("stress", "scenario"), _g("extraordinary", "business as usual", "normal course")]},
        {"id": "RTS-Art9", "facet": "recovery_options", "text": "For each recovery option, the capital and liquidity actions, measures to conserve or restore own funds, access to contingency funding sources (including collateral and intra-group liquidity transfer), measures to reduce risk and leverage or restructure business lines including divestments, and voluntary restructuring of liabilities.",
         "core": [_g("capital"), _g("liquidity", "funding")], "detail": [_g("own funds", "recapitali", "issue", "issuance", "issuing"), _g("collateral", "central bank"), _g("deleverag", "reduc", "risk-weighted"), _g("divest", "sale", "dispos"), _g("liabilit")]},
        {"id": "RTS-Art10", "facet": "recovery_options", "text": "Impact assessment for each recovery option: financial and operational impact on solvency, liquidity, funding, profitability and operations; external and systemic impact on critical functions, shareholders, customers, depositors and counterparties; valuation and other assumptions.",
         "core": [_g("impact")], "detail": [_g("solvency", "capital"), _g("liquidity"), _g("profitab"), _g("critical function", "systemic", "customer", "counterpart", "shareholder"), _g("assum", "valuation")]},
        {"id": "RTS-Art11", "facet": "recovery_options", "text": "Feasibility assessment for each recovery option: risks drawing on experience, material impediments and how they could be overcome, group-structure impediments to transferring own funds or liabilities, and solutions.",
         "core": [_g("feasib")], "detail": [_g("risk"), _g("impediment", "obstacle"), _g("group", "transfer"), _g("mitigat", "solution", "overcome")]},
        {"id": "RTS-Art12", "facet": "operational_continuity", "text": "Continuity of operations when implementing each option: internal operations (IT, suppliers, HR) and access to market infrastructure; expected timeframe; effectiveness in a range of stress scenarios; and overall recovery capacity.",
         "core": [_g("continuity", "operations")], "detail": [_g("it ", "information technology", "supplier", "vendor", "human resources", "staff"), _g("financial market infrastructure", "clearing", "payment", "settlement"), _g("timeframe", "time frame", "timeline"), _g("scenario"), _g("recovery capacity")]},
        {"id": "RTS-Art14", "facet": "communication", "text": "Communication and disclosure plan: internal communication to staff and staff representatives; external communication to shareholders, investors, authorities, counterparties, markets, FMIs, depositors and the public; proposals for managing negative market reactions; how it would be implemented; specific needs per recovery option.",
         "core": [_g("communication")], "detail": [_g("internal", "staff", "employee", "works council"), _g("external", "investor", "shareholder", "media", "public", "depositor", "counterpart"), _g("market reaction", "negative"), _g("option")]},
        {"id": "RTS-Art15", "facet": "preparatory_measures", "text": "Analysis of preparatory measures taken or necessary to facilitate implementation of the recovery plan or improve its effectiveness, with a timeline, including measures to overcome identified impediments.",
         "core": [_g("preparatory", "prepar", "readiness")], "detail": [_g("timeline", "by 20", "complet"), _g("impediment", "obstacle"), _g("effectiveness", "implement")]},
    ],
}

# --------------------------------------------------------------------------- EU: EBA GL/2021/11 indicators

EU_EBA_INDICATORS: dict[str, Any] = {
    "id": "eu-eba-gl-2021-11",
    "title": "EBA Guidelines on recovery plan indicators: categories and minimum list",
    "source": "EBA/GL/2021/11, paragraphs 21-24 and Annex II (minimum list); read via the EBA final report",
    "url": "https://www.finanssivalvonta.fi/contentassets/806516b7d32b4fe6a3e49de14d3c0a7d/2021_11_en_final-report.pdf",
    "retrieved": "2026-12-11",
    "plan_type": "recovery",
    "note": "Requirement texts here are short names of the listed indicators, not quotations of the guideline paragraphs.",
    "requirements": [
        {"id": "EBA-IND-CET1", "facet": "indicators", "text": "Capital indicator: Common Equity Tier 1 ratio.", "core": [_g("cet1", "common equity tier 1")], "detail": [_g("threshold", "trigger", "early warning", "indicator")]},
        {"id": "EBA-IND-TCR", "facet": "indicators", "text": "Capital indicator: Total Capital ratio.", "core": [_g("total capital ratio", "total capital")], "detail": [_g("threshold", "trigger", "early warning", "indicator")]},
        {"id": "EBA-IND-LR", "facet": "indicators", "text": "Capital indicator: Leverage ratio.", "core": [_g("leverage ratio", "slr", "supplementary leverage")], "detail": [_g("threshold", "trigger", "early warning", "indicator")]},
        {"id": "EBA-IND-MREL", "facet": "indicators", "text": "Capital indicator: MREL and TLAC (where relevant).", "core": [_g("mrel", "tlac", "total loss-absorbing", "loss absorbing capacity", "loss-absorbing capacity")], "detail": [_g("threshold", "trigger", "early warning", "indicator")]},
        {"id": "EBA-IND-LCR", "facet": "indicators", "text": "Liquidity indicator: Liquidity Coverage Ratio.", "core": [_g("lcr", "liquidity coverage ratio")], "detail": [_g("threshold", "trigger", "early warning", "indicator")]},
        {"id": "EBA-IND-NSFR", "facet": "indicators", "text": "Liquidity indicator: Net Stable Funding Ratio.", "core": [_g("nsfr", "net stable funding")], "detail": [_g("threshold", "trigger", "early warning", "indicator")]},
        {"id": "EBA-IND-CBE", "facet": "indicators", "text": "Liquidity indicator: available central-bank eligible unencumbered assets.", "core": [_g("central bank eligible", "central-bank eligible", "unencumbered", "eligible collateral")], "detail": [_g("threshold", "trigger", "indicator")]},
        {"id": "EBA-IND-LIQPOS", "facet": "indicators", "text": "Liquidity indicator: liquidity position.", "core": [_g("liquidity position", "liquidity buffer", "survival period", "counterbalancing capacity", "hqla")], "detail": [_g("threshold", "trigger", "indicator")]},
        {"id": "EBA-IND-ROA", "facet": "indicators", "text": "Profitability indicator: return on assets or return on equity.", "core": [_g("return on assets", "return on equity", "roa", "roe", "rote")], "detail": [_g("threshold", "trigger", "indicator")]},
        {"id": "EBA-IND-OPLOSS", "facet": "indicators", "text": "Profitability indicator: significant operational losses.", "core": [_g("operational loss")], "detail": [_g("threshold", "trigger", "indicator")]},
        {"id": "EBA-IND-NPL", "facet": "indicators", "text": "Asset quality indicator: growth rate of gross non-performing loans.", "core": [_g("non-performing", "npl", "nonperforming")], "detail": [_g("growth", "increase"), _g("threshold", "trigger", "indicator")]},
        {"id": "EBA-IND-COV", "facet": "indicators", "text": "Asset quality indicator: coverage ratio (provisions / total non-performing loans).", "core": [_g("coverage ratio", "provision")], "detail": [_g("non-performing", "npl")]},
        {"id": "EBA-IND-RATING", "facet": "indicators", "text": "Market-based indicator (rebuttable): rating under negative review or rating downgrade.", "core": [_g("rating", "downgrade")], "detail": [_g("negative", "outlook", "review")]},
        {"id": "EBA-IND-CDS", "facet": "indicators", "text": "Market-based indicator (rebuttable): CDS spread.", "core": [_g("cds", "credit default swap")], "detail": [_g("spread")]},
        {"id": "EBA-IND-STOCK", "facet": "indicators", "text": "Market-based indicator (rebuttable): stock price variation.", "core": [_g("stock price", "share price", "equity price")], "detail": [_g("variation", "decline", "fall", "drop")]},
        {"id": "EBA-IND-GDP", "facet": "indicators", "text": "Macroeconomic indicator (rebuttable): GDP variations.", "core": [_g("gdp", "gross domestic product")], "detail": [_g("variation", "decline", "contraction", "growth")]},
        {"id": "EBA-IND-SOVCDS", "facet": "indicators", "text": "Macroeconomic indicator (rebuttable): CDS of sovereigns.", "core": [_g("sovereign")], "detail": [_g("cds", "credit default swap", "spread")]},
    ],
}

CATALOGS: dict[str, dict[str, Any]] = {
    c["id"]: c for c in (US_165D_PUBLIC, US_165D_FULL, EU_BRRD_ANNEX_A, EU_RTS_2016_1075, EU_EBA_INDICATORS)
}

# Friendly aliases
ALIASES = {
    "us-public": "us-165d-public",
    "us-full": "us-165d-full",
    "brrd": "eu-brrd-annex-a",
    "rts": "eu-rts-2016-1075",
    "eba-indicators": "eu-eba-gl-2021-11",
}


def list_catalogs() -> list[dict[str, Any]]:
    return [
        {"id": c["id"], "title": c["title"], "source": c["source"], "plan_type": c["plan_type"], "n": len(c["requirements"])}
        for c in CATALOGS.values()
    ]


def load_catalog(spec: str | Path | dict[str, Any]) -> dict[str, Any]:
    """A built-in id/alias, a path to a JSON catalog, or a dict already in catalog shape.

    Several ids can be joined with '+', e.g. "eu-brrd-annex-a+eu-eba-gl-2021-11".
    """
    if isinstance(spec, dict):
        cat = spec
    else:
        s = str(spec)
        if "+" in s and not Path(s).exists():
            parts = [load_catalog(p) for p in s.split("+")]
            return {
                "id": "+".join(p["id"] for p in parts),
                "title": " + ".join(p["title"] for p in parts),
                "source": "; ".join(p["source"] for p in parts),
                "plan_type": parts[0].get("plan_type", "recovery"),
                "requirements": [r for p in parts for r in p["requirements"]],
            }
        key = ALIASES.get(s, s)
        if key in CATALOGS:
            cat = CATALOGS[key]
        else:
            p = Path(s)
            if not p.exists():
                raise KeyError(f"unknown catalog {s!r}; built-in: {sorted(CATALOGS)}")
            cat = json.loads(p.read_text(encoding="utf-8"))
    for r in cat.get("requirements", []):
        if "id" not in r or "text" not in r:
            raise ValueError("every requirement needs an id and a text")
        r.setdefault("core", [])
        r.setdefault("detail", [])
        r.setdefault("facet", "other")
    return cat
