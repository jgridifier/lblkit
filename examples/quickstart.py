"""Five-minute quickstart: audit a small EU -> US mapping and print what it finds.

    pip install -e .            # from the repository root
    python examples/quickstart.py
"""

from pathlib import Path

import polars as pl

from lblkit.gaps import audit

TOY = Path(__file__).parent / "toy"

result = audit(
    TOY / "eu.md",        # source: what must be covered (PDF, DOCX, HTML, text or a clause table)
    TOY / "us.md",        # target: what should cover it
    TOY / "mapping.csv",  # existing links: source_id, target_id (+ optional score, label)
    synonyms={"swap": "derivative", "covered swap entity": "counterparty"},
)

print(result.summary)
with pl.Config(tbl_rows=30, fmt_str_lengths=100, tbl_width_chars=180):
    print(result.to_frame().select("severity", "kind", "score", "source", "target", "reason"))

# For agents: the same result as JSON (schema: `lblkit schema`)
Path("quickstart_result.json").write_text(result.to_json())
print("wrote quickstart_result.json")
