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
import re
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
        "threshold_changed", "date_changed", "number_changed", "scope_changed", "condition_changed", "party_changed",
        "definition_added", "definition_removed", "definition_changed",
        "clause_added", "clause_deleted", "cross_reference_changed", "text_modified",
        "heading_changed", "clause_moved", "content_split", "content_merged",
        "renumbered", "editorial", "resegmented",
    },
    "recovery": {
        "section_matched", "section_added", "section_removed", "section_split", "section_merged",
        "text_added", "text_removed", "text_modified", "text_restated", "text_reworded", "text_moved", "figure_changed",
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


# ----------------------------------------------------------------------------- reasons-only output
# output="reasons" gives verdicts and plain-language reasons with no scores, probabilities,
# intervals or similarity numbers, for reviewers and agents that must not show confidence
# figures. Numbers that are facts of the text ("10 days", "EUR 50 million") are kept.
# output="compact" keeps what an agent needs to act (id, kind, severity, score, clause ids,
# reason) and drops `evidence`, so a result fits in a model's context; `limit` caps the
# findings (see `Result.to_dict`).
OUTPUT_MODES = ("full", "reasons", "compact")
DEFAULT_OUTPUT = "full"  # the CLI's --reasons-only / --compact set this
DEFAULT_LIMIT: int | None = None  # the CLI's --limit sets this
# Hooks that add fields to a compact finding (lblkit.agent adds `next`: follow-up tool calls).
COMPACT_HOOKS: list = []
_STAT = r"(?:similarity|similar|overlap|score|confidence|probability|p\s*=|q\s*=|chance)"
_STAT_PAREN = re.compile(r"\s*\((?=[^()]*" + _STAT + r")[^()]*\)", re.I)
_STAT_INLINE = (
    (re.compile(r"\b(similarity|overlap|score|confidence|probability)\s+(?:of\s+)?-?\d*\.\d+", re.I), r"\1"),
    (re.compile(r"[;,]?\s*\b[pq]\s*=\s*\d*\.?\d+(?:e-?\d+)?", re.I), ""),
    (re.compile(r"\bno higher than \d+% of random pairs", re.I), "no higher than for many unrelated pairs"),
    (re.compile(r"\b\d+% of random clause pairs are at least this similar", re.I),
     "many unrelated clause pairs are at least this similar"),
)
REASON_EVIDENCE = ("summary", "reasons", "conflicts", "categories", "missing", "extra", "missing_terms", "olir",
                   "direction_reasons", "related_path", "old_path", "new_path", "old_text", "new_text")


def plain_reason(text: str) -> str:
    """A reason with its statistics taken out: "(similarity 0.12; p=0.031)" -> ""."""
    out = _STAT_PAREN.sub("", text)
    for rx, rep in _STAT_INLINE:
        out = rx.sub(rep, out)
    return re.sub(r"\s+([.;,])", r"\1", re.sub(r"\s{2,}", " ", out)).strip()


def _words_only(x: Any) -> Any:
    """Keep text and lists of text; drop numbers (scores, weights) at any depth."""
    if isinstance(x, str):
        return plain_reason(x)
    if isinstance(x, (list, tuple)):
        items = [_words_only(v) for v in x if not isinstance(v, (int, float)) or isinstance(v, bool)]
        return [v for v in items if v not in (None, "", [], {})]
    if isinstance(x, dict):
        fields = {k: _words_only(v) for k, v in x.items() if not isinstance(v, float)}
        return {k: v for k, v in fields.items() if v not in (None, "", [], {})}
    return x


def _resolve_output(output: str | None) -> str:
    out = output or DEFAULT_OUTPUT
    if out not in OUTPUT_MODES:
        raise ValueError(f"output must be one of {OUTPUT_MODES}")
    return out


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

    def to_reasons(self) -> dict[str, Any]:
        """Verdict and plain-language reasons, no scores (see OUTPUT_MODES)."""
        d: dict[str, Any] = {"id": self.id, "kind": self.kind}
        if self.label is not None:
            d["label"] = self.label
        d.update(severity=self.severity, source=list(self.source), target=list(self.target), method=self.method,
                 reason=plain_reason(self.reason))
        details = {k: _words_only(_clean(self.evidence[k])) for k in REASON_EVIDENCE if k in self.evidence}
        details = {k: v for k, v in details.items() if v not in (None, "", [], {})}
        if details:
            d["details"] = details
        return d

    def to_compact(self, tool: str | None = None) -> dict[str, Any]:
        """What an agent needs to act, without `evidence` (see OUTPUT_MODES)."""
        d: dict[str, Any] = {"id": self.id, "kind": self.kind, "severity": self.severity,
                             "score": round(self.score, 3), "source": list(self.source), "target": list(self.target)}
        if self.label is not None:
            d["label"] = self.label
        d["reason"] = self.reason
        for hook in COMPACT_HOOKS:
            try:
                d.update(hook(self, tool) or {})
            except Exception:  # noqa: BLE001  a hook must never break the result
                pass
        return d

    def to_dict(self, output: str | None = "full") -> dict[str, Any]:
        out = _resolve_output(output)
        if out == "reasons":
            return self.to_reasons()
        if out == "compact":
            return self.to_compact()
        d = _clean(asdict(self))
        if d.get("interval") is None:
            d.pop("interval", None)
        if d.get("label") is None:
            d.pop("label", None)
        return d


def _now() -> str:
    """UTC now, or SOURCE_DATE_EPOCH when set, so repeated runs can give byte-identical JSON."""
    import os

    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    t = datetime.fromtimestamp(int(epoch), timezone.utc) if epoch and epoch.isdigit() else datetime.now(timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def select_findings(findings: list["Finding"], limit: int | None) -> list["Finding"]:
    """The `limit` most useful findings, in the usual order (severity, then score).

    A plain top-k lets one plentiful kind (hundreds of `uncovered` clauses) crowd out the rest,
    so each kind first gets an even share of the slots, filled with its most severe findings;
    slots a kind cannot use go to the next most severe findings overall. Info findings take part only
    in that second round."""
    if limit is None or limit >= len(findings):
        return list(findings)
    if limit <= 0:
        return []
    # informational findings (pointers, matched sections) only get the slots the others leave
    real = [i for i, f in enumerate(findings) if getattr(f, "severity", None) != "info"] or list(range(len(findings)))
    kinds = list(dict.fromkeys(findings[i].kind for i in real))
    share = max(1, limit // max(1, len(kinds)))
    taken: set[int] = set()
    per: dict[str, int] = {}
    for i in real:
        f = findings[i]
        if per.get(f.kind, 0) < share and len(taken) < limit:
            taken.add(i)
            per[f.kind] = per.get(f.kind, 0) + 1
    for i in range(len(findings)):
        if len(taken) >= limit:
            break
        taken.add(i)
    return [f for i, f in enumerate(findings) if i in taken]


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
    created: str = field(default_factory=lambda: _now())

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

    def to_dict(self, output: str | None = None, limit: int | None = None) -> dict[str, Any]:
        """The result as JSON-ready data.

        output="full" (default): everything, with each finding's `evidence`.
        output="reasons" (CLI --reasons-only): verdicts and plain reasons only, with no scores,
            intervals, metrics or other figures that read as confidence; counts stay.
        output="compact" (CLI --compact): findings without `evidence`, for a model's context.
        limit (CLI --limit N): keep at most N findings (see `select_findings`); `summary` still
            counts all of them and `truncated` says how many were left out, by kind."""
        from . import __version__

        out = _resolve_output(output)
        limit = DEFAULT_LIMIT if limit is None else limit
        shown = select_findings(self.findings, limit)
        truncated = None
        if len(shown) < len(self.findings):
            kept = {f.id for f in shown}
            left: dict[str, int] = {}
            for f in self.findings:
                if f.id not in kept:
                    left[f.kind] = left.get(f.kind, 0) + 1
            truncated = {"shown": len(shown), "total": len(self.findings), "left_out_by_kind": dict(sorted(left.items()))}
        if out == "compact":
            d = {
                "schema": SCHEMA_ID,
                "tool": self.tool,
                "output": "compact",
                "lblkit_version": __version__,
                "created": self.created,
                "inputs": _clean(self.inputs),
                "params": _clean(self.params),
                "summary": _clean(self.summary),
                "findings": [f.to_compact(self.tool) for f in shown],
                "warnings": list(self.warnings),
            }
            if truncated:
                d["truncated"] = truncated
            return d
        if out == "reasons":
            d = {
                "schema": SCHEMA_ID,
                "tool": self.tool,
                "output": "reasons",
                "lblkit_version": __version__,
                "created": self.created,
                "inputs": _clean(self.inputs),
                "params": _clean(self.params),
                "summary": _words_only(_clean(self.summary)),
                "findings": [f.to_reasons() for f in shown],
                "warnings": [plain_reason(w) for w in self.warnings],
            }
            if truncated:
                d["truncated"] = truncated
            return d
        d = {
            "schema": SCHEMA_ID,
            "tool": self.tool,
            "lblkit_version": __version__,
            "created": self.created,
            "inputs": _clean(self.inputs),
            "params": _clean(self.params),
            "summary": _clean(self.summary),
            "findings": [f.to_dict() for f in shown],
            "metrics": _clean(self.metrics),
            "warnings": list(self.warnings),
        }
        if truncated:
            d["truncated"] = truncated
        return d

    def to_json(self, indent: int | None = 2, output: str | None = None, limit: int | None = None) -> str:
        return json.dumps(self.to_dict(output, limit), indent=indent, ensure_ascii=False)

    def write(self, path: str | Path, output: str | None = None, limit: int | None = None) -> None:
        Path(path).write_text(self.to_json(output=output, limit=limit), encoding="utf-8")

    def to_frame(self, output: str | None = None):
        """Findings as a Polars table (one row per finding, lists joined with '; ').
        output="reasons" drops the score and calibration columns and plain-words the reasons."""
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
        df = pl.DataFrame(rows, schema=schema)
        if _resolve_output(output) == "reasons":
            df = df.drop("score", "calibrated").with_columns(pl.col("reason").map_elements(plain_reason, return_dtype=pl.String))
        return df


def validate(doc: dict[str, Any]) -> list[str]:
    """Light structural check (no jsonschema dependency). Returns a list of problems."""
    problems: list[str] = []
    if doc.get("schema") != SCHEMA_ID:
        problems.append(f"schema should be {SCHEMA_ID}")
    for key in ("tool", "findings", "summary", "inputs", "params"):
        if key not in doc:
            problems.append(f"missing {key}")
    known = KINDS.get(doc.get("tool", ""), set())
    reasons_only = doc.get("output") == "reasons"
    compact = doc.get("output") == "compact"
    if compact:
        need: tuple[str, ...] = ("id", "kind", "severity", "score", "reason", "source", "target")
    else:
        need = ("id", "kind", "severity", "reason", "method", "source", "target") + (() if reasons_only else ("score", "calibrated"))
    for i, f in enumerate(doc.get("findings", [])):
        for key in need:
            if key not in f:
                problems.append(f"finding {i}: missing {key}")
        if reasons_only:
            if "score" in f or "interval" in f:
                problems.append(f"finding {i}: reasons-only output must not carry a score")
        else:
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
        # score, calibrated and method are always present in full output; reasons-only output
        # drops score and calibrated, compact output drops calibrated, method and evidence.
        "required": ["id", "kind", "severity", "reason", "source", "target"],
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
            "details": {"type": "object", "description": "reasons-only output: words from the evidence"},
            "next": {"type": "array", "items": {"type": "object"},
                     "description": "compact output via lblkit.agent: follow-up tool calls that check or fix this finding"},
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
            "output": {"enum": list(OUTPUT_MODES), "description": "absent means full"},
            "truncated": {"type": "object", "description": "present when `limit` left findings out",
                          "properties": {"shown": {"type": "integer"}, "total": {"type": "integer"},
                                         "left_out_by_kind": {"type": "object"}}},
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
