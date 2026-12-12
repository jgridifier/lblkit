"""Shared result schema for every lblkit tool.

Every tool returns a `Result`; `Result.to_json()` is what agents read. The shape is fixed:

{
  "schema": "lblkit.result/v1",
  "tool": "gaps",                      # subcommand / module name
  "lblkit_version": "0.1.0",
  "created": "2026-12-11T17:30:00Z",
  "inputs": {...},                     # file names, row counts, hashes
  "params": {...},                     # every setting that changed the output
  "summary": {...},                    # counts per kind, headline numbers
  "findings": [Finding, ...],          # sorted by severity then score
  "metrics": {...},                    # optional: evaluation numbers when truth is given
  "warnings": ["..."]
}

A Finding:
{
  "id": "gaps-000012",
  "kind": "uncovered",                 # tool-specific, listed in KINDS below
  "severity": "high",                  # high | medium | low | info
  "score": 0.91,                       # 0..1, higher = more likely a real issue
  "calibrated": false,                 # true only if score is a calibrated probability
  "interval": [0.85, 0.95],            # optional: calibration interval (Venn-Abers, conformal)
  "source": ["eu:Art. 5(1)"],          # clause ids on the source side
  "target": ["us:§ 23.152(a)"],        # clause ids on the target side (may be empty)
  "label": "narrower",                 # optional: relation label
  "method": "fca",                     # which check produced it
  "reason": "plain sentence a reviewer can check",
  "evidence": {...}                    # method-specific detail, JSON-serialisable
}

Modules may add kinds; keep them snake_case and document them in KINDS.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

SCHEMA_ID = "lblkit.result/v1"
SEVERITIES = ("high", "medium", "low", "info")
_SEV_RANK = {s: i for i, s in enumerate(SEVERITIES)}

# Known kinds per tool. Not enforced, but `validate` warns on unknown kinds.
KINDS: dict[str, set[str]] = {
    "gaps": {
        "uncovered",  # source clause has no (credible) link
        "partial_coverage",  # linked targets miss some of the source's elements
        "combination_gap",  # every element covered somewhere, never together
        "inconsistent_coverage",  # rough sets: look-alike clauses treated differently
        "gap_pattern",  # JSM: an element combination that is never covered
        "weak_link",  # link with little support, or contradicting content
        "conflict",  # linked clauses disagree (modality, negation, numbers)
        "cycle_inconsistency",  # composition of mappings disagrees with a direct mapping
        "direction",  # equivalent / narrower / broader / alternation label for a link
        "unmapped_target",  # target clause nothing maps to (orphan)
    },
    # Same sets as lblkit.redline.KINDS and lblkit.recovery.KINDS (tests keep them in step);
    # meanings are in each module's README.
    "redline": {
        "deontic_shift", "negation_change", "obligation_added", "obligation_removed",
        "threshold_changed", "date_changed", "number_changed", "scope_changed",
        "definition_added", "definition_removed", "definition_changed",
        "clause_added", "clause_deleted", "cross_reference_changed", "text_modified",
        "heading_changed", "clause_moved", "content_split", "content_merged",
        "renumbered", "editorial", "resegmented",
    },
    "recovery": {
        "section_matched", "section_added", "section_removed", "section_split", "section_merged",
        "text_added", "text_removed", "text_modified", "text_moved", "figure_changed",
        "responsibility_changed", "table_changed",
        "option_added", "option_removed", "indicator_added", "indicator_removed",
        "scenario_added", "scenario_removed", "strategy_added", "strategy_removed",
        "threshold_changed", "entity_added", "entity_removed",
        "requirement_covered", "requirement_partial", "requirement_missing",
        "requirement_coverage_changed",
    },
    # partial / unbalanced optimal transport (lblkit.ot); same meanings as under "gaps"
    "ot": {"uncovered", "unmapped_target", "weak_link"},
    # kernel two-sample tests (lblkit.twosample); meanings in lblkit.twosample.KINDS,
    # plus "uncovered" from remainder() (an unmapped clause with no close counterpart)
    "twosample": {"thin_region", "thin_concept", "test_location", "uncovered"},
    # label-free calibration (lblkit.calib): P(link is wrong), label right / unsure / likely wrong
    "calib": {"link_verdict"},
}


def _clean(x: Any) -> Any:
    """Make numpy/polars scalars and NaN JSON-safe."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        seq = sorted(x) if isinstance(x, (set, frozenset)) else x
        return [_clean(v) for v in seq]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (ValueError, TypeError):
            pass
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return round(x, 6)
    return x


@dataclass
class Finding:
    kind: str
    score: float
    reason: str
    method: str
    source: list[str] = field(default_factory=list)
    target: list[str] = field(default_factory=list)
    severity: str | None = None
    calibrated: bool = False
    interval: list[float] | None = None
    label: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def __post_init__(self) -> None:
        self.score = float(min(1.0, max(0.0, self.score)))
        if self.severity is None:
            self.severity = severity_for(self.score)
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")

    def to_dict(self) -> dict[str, Any]:
        d = _clean(asdict(self))
        if d.get("interval") is None:
            d.pop("interval", None)
        if d.get("label") is None:
            d.pop("label", None)
        return d


def severity_for(score: float, high: float = 0.8, medium: float = 0.5, low: float = 0.2) -> str:
    if score >= high:
        return "high"
    if score >= medium:
        return "medium"
    if score >= low:
        return "low"
    return "info"


@dataclass
class Result:
    tool: str
    findings: list[Finding] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    def finalize(self) -> "Result":
        """Sort findings, assign ids, fill the per-kind summary."""
        self.findings.sort(key=lambda f: (_SEV_RANK[cast(str, f.severity)], -f.score, f.kind, f.source, f.target))
        for i, f in enumerate(self.findings):
            f.id = f"{self.tool}-{i:06d}"
        counts: dict[str, int] = {}
        for f in self.findings:
            counts[f.kind] = counts.get(f.kind, 0) + 1
        self.summary.setdefault("findings", len(self.findings))
        self.summary.setdefault("by_kind", dict(sorted(counts.items())))
        sev: dict[str, int] = {s: 0 for s in SEVERITIES}
        for f in self.findings:
            sev[cast(str, f.severity)] += 1  # set by Finding.__post_init__
        self.summary.setdefault("by_severity", sev)
        return self

    def to_dict(self) -> dict[str, Any]:
        from . import __version__

        return {
            "schema": SCHEMA_ID,
            "tool": self.tool,
            "lblkit_version": __version__,
            "created": self.created,
            "inputs": _clean(self.inputs),
            "params": _clean(self.params),
            "summary": _clean(self.summary),
            "findings": [f.to_dict() for f in self.findings],
            "metrics": _clean(self.metrics),
            "warnings": list(self.warnings),
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def write(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    def to_frame(self):
        """Findings as a Polars table (one row per finding, lists joined with '; ')."""
        import polars as pl

        rows = []
        for f in self.findings:
            rows.append(
                {
                    "id": f.id,
                    "kind": f.kind,
                    "severity": f.severity,
                    "score": f.score,
                    "calibrated": f.calibrated,
                    "source": "; ".join(f.source),
                    "target": "; ".join(f.target),
                    "label": f.label,
                    "method": f.method,
                    "reason": f.reason,
                }
            )
        schema = {
            "id": pl.String, "kind": pl.String, "severity": pl.String, "score": pl.Float64,
            "calibrated": pl.Boolean, "source": pl.String, "target": pl.String, "label": pl.String,
            "method": pl.String, "reason": pl.String,
        }
        return pl.DataFrame(rows, schema=schema)


def validate(doc: dict[str, Any]) -> list[str]:
    """Light structural check (no jsonschema dependency). Returns a list of problems."""
    problems: list[str] = []
    if doc.get("schema") != SCHEMA_ID:
        problems.append(f"schema should be {SCHEMA_ID}")
    for key in ("tool", "findings", "summary", "inputs", "params"):
        if key not in doc:
            problems.append(f"missing {key}")
    known = KINDS.get(doc.get("tool", ""), set())
    for i, f in enumerate(doc.get("findings", [])):
        for key in ("id", "kind", "severity", "score", "reason", "method", "source", "target", "calibrated"):
            if key not in f:
                problems.append(f"finding {i}: missing {key}")
        s = f.get("score")
        if not isinstance(s, (int, float)) or not 0 <= s <= 1:
            problems.append(f"finding {i}: score must be in [0, 1]")
        if f.get("severity") not in SEVERITIES:
            problems.append(f"finding {i}: bad severity")
        if known and f.get("kind") not in known:
            problems.append(f"finding {i}: unknown kind {f.get('kind')!r} for tool {doc.get('tool')}")
    return problems


def json_schema() -> dict[str, Any]:
    """JSON Schema (draft 2020-12) for agents that validate tool output."""
    finding = {
        "type": "object",
        "required": ["id", "kind", "severity", "score", "calibrated", "reason", "method", "source", "target"],
        "properties": {
            "id": {"type": "string"},
            "kind": {"type": "string"},
            "severity": {"enum": list(SEVERITIES)},
            "score": {"type": "number", "minimum": 0, "maximum": 1},
            "calibrated": {"type": "boolean"},
            "interval": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            "source": {"type": "array", "items": {"type": "string"}},
            "target": {"type": "array", "items": {"type": "string"}},
            "label": {"type": "string"},
            "method": {"type": "string"},
            "reason": {"type": "string"},
            "evidence": {"type": "object"},
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "type": "object",
        "required": ["schema", "tool", "lblkit_version", "created", "inputs", "params", "summary", "findings"],
        "properties": {
            "schema": {"const": SCHEMA_ID},
            "tool": {"type": "string"},
            "lblkit_version": {"type": "string"},
            "created": {"type": "string"},
            "inputs": {"type": "object"},
            "params": {"type": "object"},
            "summary": {"type": "object"},
            "findings": {"type": "array", "items": finding},
            "metrics": {"type": "object"},
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
    }
