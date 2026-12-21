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
                     "already links across; near 1 means covered in fewer clauses, near 0 means look for a gap."),
    "test_location": ("A clause where the two corpora differ most (informational).",
                      "Use as a starting point for reading; not a finding by itself."),
}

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

    tools = [tool] if tool else list(KINDS)
    out, seen = [], set()
    for t in tools:
        for k in sorted(KINDS.get(t, ())):
            if k not in seen:
                seen.add(k)
                out.append({"tool": t, **describe_kind(k, t)})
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
    elif kind in ("thin_region", "thin_concept", "unmapped_target", "inconsistent_coverage", "gap_pattern"):
        ids = (s or t)[:10]
        if ids:
            out.append({"tool": "get_clauses", "args": {"side": "source" if s else "target", "ids": ids},
                        "why": "read the clauses"})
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
