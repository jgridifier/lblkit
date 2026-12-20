"""Corpus graph and readers: every format lands in the same graph, and plain clause tables give
the same structure lblkit always inferred."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import lblkit
from lblkit.graph import CorpusGraph, infer_role
from lblkit.io import CLAUSE_SCHEMA, load_corpus
from lblkit.ot.gw import structural_distance
from lblkit.readers import XMLProfile, formats, read, register, sniff

D = Path(__file__).parent / "data" / "readers"


def cites(g: CorpusGraph) -> set[tuple[str, str | None]]:
    return set(g.edges.filter(pl.col("type") == "cites").select("src", "dst").iter_rows())


@pytest.mark.parametrize("name,fmt", [("uslm_small.xml", "uslm"), ("akn_small.xml", "akn"),
                                      ("s1000d/DMC-EXC1-A-29-10-00-00A-520A-A.XML", "s1000d"),
                                      ("dita/replace-teeth.dita", "dita"), ("md/contract.md", "markdown")])
def test_sniff(name, fmt):
    assert sniff(D / name) == fmt


def test_every_format_gives_the_shared_clause_table():
    for src in ["uslm_small.xml", "akn_small.xml", "s1000d", "dita", "md"]:
        g = read(D / src)
        c = g.clauses()
        assert list(c.schema) == list(CLAUSE_SCHEMA)
        assert c.height > 0 and c["clause_id"].n_unique() == c.height
        assert all(t.strip() for t in c["text"])
        # every node but the roots hangs off a node that exists
        ids = set(g.units["clause_id"])
        assert all(p is None or p in ids for p in g.units["parent_id"])


def test_uslm_structure_refs_terms():
    g = read(D / "uslm_small.xml")
    s2b = "uslm_small:/us/act/example/s2/b"
    assert (s2b, "uslm_small:/us/act/example/s2/a") in cites(g)
    assert (s2b, "uslm_small:/us/act/example/s1/1") in cites(g)
    assert (s2b, None) in cites(g)  # 29 U.S.C. 654 is outside what was read: kept, unresolved
    assert set(g.terms()["term"]) == {"heavy equipment", "operator"}
    assert g.units.filter(pl.col("clause_id") == s2b)["heading"][0] == "Inspection"
    assert set(g.edges["provenance"]) >= {"markup"}


def test_akn_fragment_only_resolves_inside_documents_that_were_read():
    g = read(D / "akn_small.xml")
    c = cites(g)
    assert ("akn_small:art_2__para_2", "akn_small:art_2__para_1") in c
    assert ("akn_small:art_2__para_2", "akn_small:art_1") in c      # this act, by its FRBR URI
    assert ("akn_small:art_2__para_2", None) in c                   # Article 1 of another act
    assert g.terms()["term"].to_list() == ["machinery"]
    assert g.text_of("akn_small:art_1__para_1").startswith("‘machinery’ means")


def test_s1000d_folder_resolves_dmrefs_and_roles():
    g = read(D / "s1000d")
    assert g.meta["format"] == "s1000d"
    c = cites(g)
    proc, desc = "DMC-EXC1-A-29-10-00-00A-520A-A", "DMC-EXC1-A-29-10-00-00A-040A-A"
    assert any(s.startswith(proc) and d and d.startswith(desc) for s, d in c)   # dmRef across modules
    assert any(d == f"{proc}:stp-0001" for _, d in c)                             # internalRef
    roles = dict(g.clauses().join(g.units.select("clause_id", "role"), on="clause_id")
                 .select("text", "role").iter_rows())
    assert roles["Release all hydraulic pressure before you loosen any fitting. Fluid under pressure can penetrate skin."] == "warning"
    assert roles["Cap open ports at once to keep dirt out of the system."] == "caution"
    assert roles["Lower the boom and bucket to the ground and stop the engine."] == "procedure"
    heads = set(g.clauses()["heading"])
    assert "Relief valve" in heads and "Main relief valve - Remove procedure" in heads


def test_dita_cross_topic_links_definitions_and_note_roles():
    g = read(D / "dita")
    assert ("replace-teeth:p2", "wear-parts:def-adapter") in cites(g)
    assert ("wear-parts:p6", "replace-teeth:replace-teeth") in cites(g)
    assert set(g.terms()["term"]) == {"adapter", "tooth"}
    r = dict(g.units.select("text", "role").iter_rows())
    assert r["Never work under a raised bucket."] == "caution"
    assert r["Fit the new tooth and a new pin."] == "procedure"


def test_markdown_heading_tree_and_links():
    g = read(D / "md")
    assert ("contract:p6", "manual:relief-valve") in cites(g)
    assert ("contract:p8", "contract:2-maintenance") in cites(g)
    p5 = g.units.filter(pl.col("clause_id") == "contract:p5")
    assert p5["parent_id"][0] == "contract:2-maintenance" and p5["role"][0] == "requirement"


def test_load_corpus_reads_structured_xml_through_the_readers():
    df = load_corpus(D / "akn_small.xml")
    assert df["clause_id"].to_list() == ["akn_small:art_1__para_1", "akn_small:art_2__para_1", "akn_small:art_2__para_2"]
    assert df["label"].to_list() == ["1", "1", "2"]


def test_from_clauses_matches_gw_structure_and_keeps_clauses():
    df = pl.DataFrame({
        "clause_id": ["§ 1", "§ 1(a)", "§ 1(b)", "§ 1(b) cont", "§ 2", "§ 2(a)"],
        "text": ["Scope.", "This applies to loaders.", "See paragraph (a).", "Continued text.",
                 "General.", "Comply with § 1(b)."],
    })
    g = CorpusGraph.from_clauses(df)
    ids, texts = df["clause_id"].to_list(), df["text"].to_list()
    assert np.allclose(g.structural_distance(ids), structural_distance(ids, texts))
    assert g.clauses()["text"].to_list() == texts
    assert set(g.edges["provenance"]) == {"inferred"}


def test_markup_only_structure_option():
    g = read(D / "uslm_small.xml")
    ids = g.ids
    full, tree = g.structural_distance(ids), g.structural_distance(ids, xref=False)
    i, j = ids.index("uslm_small:/us/act/example/s2/b"), ids.index("uslm_small:/us/act/example/s1/1")
    assert full[i, j] / full.mean() < tree[i, j] / tree.mean()   # the reference brings them closer


def test_save_load_roundtrip(tmp_path):
    g = read(D / "dita")
    h = CorpusGraph.load(g.save(tmp_path / "g"))
    assert h.units.equals(g.units) and h.edges.equals(g.edges) and h.meta["format"] == "dita"
    assert lblkit.readers.load_graph(tmp_path / "g").units.equals(g.units)


def test_text_fallback_and_mixed_folder(tmp_path):
    (tmp_path / "policy.txt").write_text("1. The operator shall wear a seat belt.\n\n2. See clause 1.", encoding="utf-8")
    (tmp_path / "rule.md").write_text("# Rule\n\nSeat belts must be worn.\n", encoding="utf-8")
    g = read(tmp_path)
    assert set(g.meta["formats"]) == {"markdown", "clauses"}
    assert g.clauses().height == 3


def test_register_a_new_profile(tmp_path):
    register(XMLProfile(name="toyspec", roots=("spec",), containers=frozenset({"req"}), heading=("name",),
                        refs=(("see", "to"),)))
    f = tmp_path / "s.xml"
    f.write_text('<spec><req id="r1"><name>Brakes</name>Brakes shall hold.</req>'
                 '<req id="r2"><name>Test</name>Test brakes <see to="r1">per r1</see>.</req></spec>', encoding="utf-8")
    assert sniff(f) == "toyspec" and "toyspec" in formats()
    g = read(f)
    assert ("s:r2", "s:r1") in cites(g)


@pytest.mark.parametrize("text,role", [("The operator shall inspect the bucket.", "requirement"),
                                       ('"Bucket" means the digging attachment.', "definition"),
                                       ("WARNING: hot fluid.", "warning"),
                                       ("Remove the four bolts.", "procedure"),
                                       ("The pump is driven by the engine.", "info")])
def test_infer_role(text, role):
    assert infer_role(text) == role


def test_cli_graph(tmp_path, capsys):
    from lblkit.cli import main
    assert main(["graph", str(D / "s1000d"), "-o", str(tmp_path / "g")]) == 0
    assert (tmp_path / "g" / "edges.parquet").exists()
    assert '"s1000d"' in capsys.readouterr().out
