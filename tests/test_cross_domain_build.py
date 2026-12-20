"""Parsing rules of the cross-domain benchmark builder (no network)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "xd_build", Path(__file__).resolve().parents[1] / "benchmarks" / "cross_domain" / "build.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def test_dod_unique_follows_the_70_rule():
    assert not B.dod_unique("215.403-1")   # supplements FAR 15.403-1
    assert not B.dod_unique("201.101")
    assert B.dod_unique("215.371-3")       # section 71
    assert B.dod_unique("234.7002")        # subpart 70
    assert B.dod_unique("215.404-71")      # subsection 71
    assert B.dod_unique("252.204-7012")    # DoD clause


def test_control_ids_normalise_to_the_nist_target_ids():
    assert B.ctl("AC-02") == "53:ac-2"
    assert B.ctl("SI-3") == "53:si-3"
    assert B.ctl("AC-2(1)") == "53:ac-2.1"
    assert B.ctl("nonsense") is None


def test_citations_that_give_the_answer_away_are_removed():
    t = B.strip_cites("When applying the exception under FAR 15.403-1(b)(3), see 212.102(a)(ii).")
    assert "15.403" not in t and "212.102" not in t and "FAR" not in t
    assert "When applying the exception" in t


def test_attack_text_drops_citations_and_links():
    o = {"name": "Phishing", "description": "Adversaries send [mail](https://x.y) (Citation: Foo 2020) to <code>users</code>."}
    assert B.attack_text(o) == "Phishing. Adversaries send mail to users."
