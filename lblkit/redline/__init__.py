"""Clause-aligned redlines and material-change extraction between document versions.

    from lblkit.redline import compare
    res = compare("rule_2019.pdf", "rule_2024.pdf")
    res.changes()                  # Polars table of material changes
    res.write_html("redline.html") # side-by-side table + inline redline
    res.write_docx("redline.docx") # Word document with tracked changes
    res.to_json()                  # lblkit.result/v1 JSON for agents
"""

from .classify import KINDS, deontic_profile, find_numbers
from .compare import CHANGES_SCHEMA, RedlineResult, compare

__all__ = ["compare", "RedlineResult", "CHANGES_SCHEMA", "KINDS", "deontic_profile", "find_numbers"]
