"""What each finding kind means and what an agent should do about it.

`KIND_GUIDE[kind] = (meaning, what to do next)`, written for a model that has to decide its
next step from a finding alone. `next_steps(finding, tool)` turns that advice into concrete
follow-up tool calls (the `next` field of a compact finding), so an agent can confirm or fix a
finding without working out which call comes next.
"""

from __future__ import annotations

from typing import Any

KIND_GUIDE: dict[str, tuple[str, str]] = {
    # gaps (and ot / calib / twosample where the kind is shared)
    "uncovered": ("A source clause has no credible link to any target clause.",
                  "Call explain_gap to see whether it reads as a real gap or a missing link, then "
                  "suggest_targets for candidate links. Report it as a gap only if no candidate fits."),
    "partial_coverage": ("The linked targets cover the source only in part; the reason names the missing words.",
                         "Call explain_gap or read the clauses (get_clauses) and check whether another "
                         "target covers the missing part."),
    "combination_gap": ("Each element of the source is covered somewhere, but never by one target together.",
                        "Read the clauses; decide whether the obligation needs the elements together."),
    "inconsistent_coverage": ("Clauses that look alike are linked differently (one covered, its twin not).",
                              "Compare the twins with compare_pair; link the uncovered twin or explain the difference."),
    "gap_pattern": ("A combination of elements that no source clause with it is ever covered for.",
                    "Treat as a theme-level gap; list the clauses in `source` and check them as a group."),
    "weak_link": ("A link with little support: the texts share little, or a better target exists.",
                  "Call explain_link for the exact reasons and what would have to change; if the evidence "
                  "names a better candidate, compare it with compare_pair before replacing the link."),
    "conflict": ("Linked clauses disagree: obligation vs permission, a negation, or different numbers.",
                 "Call compare_pair on the two clause texts and quote both to a person; conflicts are "
                 "usually the most important findings."),
    "cycle_inconsistency": ("Going through a middle document gives a different answer than the direct mapping.",
                            "Read the three clauses; one of the mappings is likely wrong."),
    "direction": ("Relation label for a link: equivalent, narrower, broader, overlap or alternation.",
                  "Informational. Use the label when describing how well a link covers its source."),
    "unmapped_target": ("A target clause that nothing maps to.",
                        "Usually fine (the target can say more); check it if the target should mirror the source."),
    "link_verdict": ("Label-free probability that a link is wrong, with a right / unsure / likely-wrong label.",
                     "Review likely-wrong links first with explain_link."),
    "thin_region": ("A group of clauses on one side whose topic the other side barely covers.",
                    "Read the clauses (get_clauses) and check whether the other side covers the topic elsewhere."),
    "thin_concept": ("A shared topic that is thinner on one side; the reason names its words and the words "
                     "the thinner side hardly uses.",
                     "Read the clauses in source/target (nearest the topic's centre) on both sides before calling it "
                     "a gap. If the reason says it may be drafting style, the topic is probably there in other words. "
                     "With a mapping, linked_in_mapping is the share of the thicker side's clauses the mapping "
                     "already links across; near 1 means covered in fewer clauses, near 0 means look for a gap. "
                     "A label starting not_significant (severity info) did not pass the test: treat it as a place "
                     "to read, not as a finding."),
    "test_location": ("A clause where the two corpora differ most (informational).",
                      "Use as a starting point for reading; not a finding by itself."),
}

_QUOTE = "Quote the old and new text from the evidence to a person."
_INFO = "Informational; no action unless the reader cares about layout."
KIND_GUIDE.update({
    # redline
    "deontic_shift": ("A duty word changed: shall to may (weakened), may to shall, shall to shall not.",
                      _QUOTE + " This is usually the most important kind of change."),
    "negation_change": ("A not, no or without was added or removed: the rule may now say the opposite.", _QUOTE),
    "obligation_added": ("A whole clause with shall, must or required is new.", _QUOTE),
    "obligation_removed": ("A whole clause with shall, must or required is gone.", _QUOTE),
    "threshold_changed": ("A number next to a comparative changed (at least 4.5%, within 30 days).",
                          "Report old and new values and the direction from the evidence."),
    "condition_changed": ("A bound, time order, condition, quantifier or and/or flipped (at least to at most, "
                          "before to after, if to unless, all to some).", _QUOTE + " Name the flipped pair."),
    "party_changed": ("Two parties traded places: who must do what to whom changed.", _QUOTE),
    "date_changed": ("A calendar date changed.", "Report old and new dates."),
    "number_changed": ("A number changed outside a threshold.", "Check whether it is a value or a reference."),
    "scope_changed": ("Narrowing (except, only, solely) or broadening (including, any) words were added or removed.",
                      _QUOTE),
    "definition_added": ("A defined term appeared.", "Check where the term is used."),
    "definition_removed": ("A defined term disappeared.", "Check whether clauses still use it."),
    "definition_changed": ("A defined term's meaning changed.", _QUOTE + " Every clause using the term changes too."),
    "clause_added": ("A clause with no duty word is new.", "Read it; most are context or examples."),
    "clause_deleted": ("A clause with no duty word is gone.", "Read it; most are context or examples."),
    "cross_reference_changed": ("A reference like § 1005.18(b) or Article 5(2) changed.",
                                "Check that the new reference points where it should."),
    "text_modified": ("Other wording changed; the score grows with how much.", "Read high-scoring ones."),
    "heading_changed": ("A heading changed.", _INFO),
    "clause_moved": ("The same clause in a new position.", _INFO),
    "content_split": ("A new clause is text that already existed elsewhere (split out).", _INFO),
    "content_merged": ("Clauses were joined into one.", _INFO),
    "renumbered": ("Clauses that only changed number.", _INFO),
    "editorial": ("Punctuation, case or spacing only.", _INFO),
    "resegmented": ("The same words, split into paragraphs differently.", _INFO),
    # recovery and resolution plans
    "requirement_missing": ("The plan has no evidence for a requirement of the catalog.",
                            "Confirm with get_clauses or a text search before reporting it; then report it."),
    "requirement_partial": ("The plan mentions a requirement but does not describe it fully.",
                            "Quote the evidence sentence and say what is missing."),
    "requirement_covered": ("The plan has evidence for a requirement.", "Informational; the evidence is quoted."),
    "requirement_coverage_changed": ("A requirement's coverage changed between the two plans.",
                                     "Report old and new status."),
    "section_added": ("A section in plan B has no counterpart in plan A.", "Read its title; new sections often "
                      "answer a requirement."),
    "section_removed": ("A section of plan A has no counterpart in plan B.", "Check whether its content moved."),
    "section_split": ("One section of plan A became several in plan B.", _INFO),
    "section_merged": ("Several sections of plan A became one in plan B.", _INFO),
    "section_matched": ("A section found in both plans.", _INFO),
    "text_added": ("A sentence in plan B has no close match in plan A.",
                   "Read high-scoring ones; much is restated boilerplate."),
    "text_removed": ("A sentence of plan A has no close match in plan B.", "Check whether its point survives."),
    "text_restated": ("A sentence reworded with the same meaning (same figures, names and modality).", _INFO),
    "text_reworded": ("A sentence reworded; figures, names and duty words match but the wording differs more.",
                      "Read it if the section matters; usually no change in substance."),
    "text_moved": ("A sentence moved to another section.", _INFO),
    "figure_changed": ("A number in a matched sentence changed (a ratio, an amount).", "Report old and new values."),
    "table_changed": ("A table's rows differ between the plans.", "Read the table in both plans; row matching "
                      "is by text, so a reformatted table can show as many changed rows."),
    "scenario_added": ("A stress or failure scenario appears in plan B only.", "Report it."),
    "scenario_removed": ("A scenario of plan A is gone.", "Report it."),
    "strategy_added": ("A resolution or recovery strategy term appears in plan B and not in plan A.",
                       "Keyword match: check plan A for the same strategy in other words before reporting."),
    "strategy_removed": ("A strategy term of plan A is gone.", "Keyword match: check plan B in other words."),
    "indicator_added": ("A recovery indicator appears in plan B only.", "Report it with its threshold."),
    "indicator_removed": ("A recovery indicator of plan A is gone.", "Report it."),
    "option_added": ("A recovery option appears in plan B only.", "Report it."),
    "option_removed": ("A recovery option of plan A is gone.", "Report it."),
    "entity_added": ("A legal entity is named in plan B only.", "Keyword match: check for a renamed entity."),
    "entity_removed": ("A legal entity named in plan A is gone.", "Keyword match: check for a renamed entity."),
    "responsibility_changed": ("Who is responsible for something changed.", _QUOTE),
})

# agent tool names, as an agent knows them, to the internal tool that makes their findings
TOOL_ALIASES = {"audit_mapping": ["gaps"], "explain_link": ["gaps"], "explain_gap": ["gaps"],
                "suggest_targets": ["gaps"], "compare_corpora": ["twosample", "ot"], "calibrate_links": ["calib"],
                "compare_plans": ["recovery"], "redline": ["redline"]}

_REDLINE = ("A change between two versions of a document; the kind names the change "
            "(threshold_changed, obligation_added, deontic_shift, ...).",
            "Quote the old and new text from the evidence; material kinds (deontic_shift, negation_change, "
            "obligation_*, threshold_changed, condition_changed, party_changed, date_changed) matter most.")
_RECOVERY = ("A change between two versions of a recovery or resolution plan, or a requirement's coverage.",
             "requirement_missing and requirement_partial need a person; the others describe what changed.")


def describe_kind(kind: str, tool: str | None = None) -> dict[str, str]:
    if kind in KIND_GUIDE:
        meaning, todo = KIND_GUIDE[kind]
    elif tool == "recovery" or kind.startswith(("requirement_", "section_", "scenario_", "strategy_", "indicator_",
                                                "option_", "entity_")):
        meaning, todo = _RECOVERY
    else:
        meaning, todo = _REDLINE
    return {"kind": kind, "meaning": meaning, "what_to_do": todo}


def kinds_table(tool: str | None = None) -> list[dict[str, str]]:
    from ..schema import KINDS

    if tool and tool not in KINDS and tool not in TOOL_ALIASES:
        from ..errors import LblkitError

        raise LblkitError(f"Unknown tool {tool!r} for kinds.", code="bad_input",
                          hint="Use an agent tool name (" + ", ".join(TOOL_ALIASES) + ") or one of "
                               + ", ".join(KINDS) + ".")
    tools = TOOL_ALIASES.get(tool, [tool]) if tool else list(KINDS)
    out: list[dict[str, str]] = []
    row: dict[str, dict[str, str]] = {}
    for t in tools:
        for k in sorted(KINDS.get(t, ())):
            if k in row:  # the same kind from a second tool (uncovered: gaps, ot, twosample): name both
                row[k]["tool"] += f", {t}"
                continue
            row[k] = {"tool": t, **describe_kind(k, t)}
            out.append(row[k])
    return out


def next_steps(f: Any, tool: str | None = None) -> list[dict[str, Any]]:
    """Follow-up tool calls for one finding. Arguments name only what the finding knows (clause
    ids); the corpus and mapping arguments are the ones the finding's own call used."""
    s = list(getattr(f, "source", []) or [])
    t = list(getattr(f, "target", []) or [])
    kind = getattr(f, "kind", "")
    ev = getattr(f, "evidence", {}) or {}
    out: list[dict[str, Any]] = []
    if tool in ("redline", "recovery", "judges") or getattr(f, "severity", None) == "info":
        return out  # informational findings need no follow-up
    if kind in ("weak_link", "link_verdict") and s and t:
        out.append({"tool": "explain_link", "args": {"source_id": s[0], "target_id": t[0]},
                    "why": "why it scores low; what would pass"})
        better = ev.get("better_candidate") if isinstance(ev, dict) else None
        if isinstance(better, dict) and better.get("target_id"):
            out.append({"tool": "explain_link", "args": {"source_id": s[0], "target_id": better["target_id"]},
                        "why": "closer target named in the evidence"})
    elif kind in ("conflict", "direction", "cycle_inconsistency") and s and t:
        out.append({"tool": "explain_link", "args": {"source_id": s[0], "target_id": t[0]},
                    "why": "pair verdict, reasons and both texts"})
    elif kind in ("uncovered", "partial_coverage", "combination_gap") and s and tool in (None, "gaps", "ot", "twosample"):
        out.append({"tool": "explain_gap", "args": {"source_id": s[0]},
                    "why": "real gap or missing link"})
    elif kind == "inconsistent_coverage" and s:
        cands = [c.get("target_id") for c in (ev.get("candidates") or []) if isinstance(c, dict)] if isinstance(ev, dict) else []
        target = next((c for c in cands if c), None) or (t[0] if t else None)
        if target:
            out.append({"tool": "explain_link", "args": {"source_id": s[0], "target_id": target},
                        "why": "would the twin's target fit this clause too (scored as if added)"})
        twins = (ev.get("neighbours") or []) if isinstance(ev, dict) else []
        out.append({"tool": "get_clauses", "args": {"side": "source", "ids": [s[0], *twins[:2]]},
                    "why": "read the clause next to its linked twin" if twins else "read the clause"})
    elif kind in ("thin_region", "thin_concept", "unmapped_target", "inconsistent_coverage", "gap_pattern"):
        ids = (s or t)[:10]
        if ids:
            out.append({"tool": "get_clauses", "args": {"side": "source" if s else "target", "ids": ids[:5]},
                        "why": "read the clauses"})
        near = (ev.get("nearest_on_other_side") or []) if isinstance(ev, dict) else []
        if near and kind == "thin_region":
            out.append({"tool": "get_clauses", "args": {"side": "target" if s else "source", "ids": near[:3]},
                        "why": "the closest clauses on the other side: do they cover the same ground?"})
    return out


def _compact_hook(f: Any, tool: str | None) -> dict[str, Any]:
    steps = next_steps(f, tool)
    return {"next": steps} if steps else {}


def install() -> None:
    """Add `next` (follow-up tool calls) to every compact finding."""
    from .. import schema

    if _compact_hook not in schema.COMPACT_HOOKS:
        schema.COMPACT_HOOKS.append(_compact_hook)


__all__ = ["KIND_GUIDE", "describe_kind", "kinds_table", "next_steps", "install"]
