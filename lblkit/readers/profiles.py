"""Built-in XML profiles. Each one is the whole description of a format; the engine does the rest.

    uslm     US legislation (US Code, public laws, bills) in GPO / House USLM XML
    akn      Akoma Ntoso / LegalDocML: EU, UK, African, Latin American and other legislation
    s1000d   S1000D data modules: aerospace, defence and heavy-equipment technical manuals
    dita     DITA topics (concept, task, reference, glossary): product manuals, policies, SOPs
"""

from __future__ import annotations

from .xmlengine import XMLProfile, local

USLM = XMLProfile(
    name="uslm",
    roots=("uscDoc", "lawDoc", "pLaw", "bill", "resolution", "statute", "amendment"),
    namespaces=("xml.house.gov/schemas/uslm", "schemas.gpo.gov/xml/uslm"),
    containers=frozenset("""title subtitle chapter subchapter part subpart division subdivision article
        section subsection paragraph subparagraph clause subclause item subitem subsubitem level
        appendix""".split()),
    skip=frozenset("meta toc sidenote notes note sourceCredit page footnote layout".split()),
    num=("num",),
    heading=("heading",),
    id_attrs=("identifier", "id"),
    refs=(("ref", "href"),),
    defs=("def",),
    terms=("term",),
)

def _akn_aliases(root):
    """FRBR work and expression URIs from the metadata (FRBRthis / FRBRuri)."""
    return [e.get("value") for e in root.iter() if local(e.tag) in ("FRBRthis", "FRBRuri") and e.get("value")]


AKN = XMLProfile(
    name="akn",
    roots=("akomaNtoso",),
    namespaces=("legaldocml/ns/akn", "akomantoso.org"),
    containers=frozenset("""book tome part subpart title subtitle chapter subchapter section subsection
        article paragraph subparagraph point list indent alinea clause subclause division subdivision
        rule subrule level hcontainer recital citation item""".split()),
    skip=frozenset("meta toc coverPage authorialNote componentRef noteRef".split()),
    num=("num",),
    heading=("heading", "subheading"),
    id_attrs=("eId", "wId", "id", "GUID"),
    refs=(("ref", "href"), ("rref", "from"), ("dref", "href")),
    aliases=_akn_aliases,
    defs=("def",),
    terms=("term",),
)


def _dm_code(el) -> str | None:
    """S1000D data module code from a <dmCode> element: MODEL-SDC-SYS-SUBSUBSUB-ASSY-DISASSYV-INFOV-LOC."""
    if el is None:
        return None
    a = el.get
    if not a("modelIdentCode"):
        return None
    return (f"{a('modelIdentCode')}-{a('systemDiffCode')}-{a('systemCode')}-{a('subSystemCode')}{a('subSubSystemCode')}"
            f"-{a('assyCode')}-{a('disassyCode')}{a('disassyCodeVariant')}-{a('infoCode')}{a('infoCodeVariant')}"
            f"-{a('itemLocationCode')}")


def _find(el, name):
    return next((e for e in el.iter() if local(e.tag) == name), None)


def _s1000d_native(el):
    if local(el.tag) == "dmodule":
        ident = _find(el, "dmIdent")
        return _dm_code(_find(ident, "dmCode")) if ident is not None else None
    return None


def _s1000d_target(el):
    return _dm_code(_find(el, "dmCode"))


def _s1000d_title(root):
    t = _find(root, "dmTitle")
    if t is None:
        return None
    parts = [(e.text or "").strip() for e in t.iter() if local(e.tag) in ("techName", "infoName")]
    return " - ".join(p for p in parts if p) or None


S1000D = XMLProfile(
    name="s1000d",
    roots=("dmodule",),
    namespaces=(),
    containers=frozenset("""levelledPara proceduralStep mainProcedure preliminaryRqmts closeRqmts
        warning caution crewDrillStep isolationStep faultIsolation commonInfo""".split()),
    units=frozenset("para notePara warningAndCautionPara simplePara attentionListItemPara".split()),
    skip=frozenset("""identAndStatusSection idstatus referencedApplicGroup applic graphic symbol
        reqCondGroup reqSupportEquips reqSupplies reqSpares""".split()),
    num=(),
    heading=("title",),
    id_attrs=("id",),
    refs=(("internalRef", "internalRefId"), ("dmRef", "")),
    target=_s1000d_target,
    native_id=_s1000d_native,
    doc_heading=_s1000d_title,
    roles={"warning": "warning", "caution": "caution", "note": "note", "proceduralStep": "procedure",
           "crewDrillStep": "procedure", "isolationStep": "procedure"},
    suffixes=(".xml", ".sgm"),
)

DITA = XMLProfile(
    name="dita",
    roots=("topic", "concept", "task", "reference", "glossentry", "glossgroup", "troubleshooting"),
    namespaces=(),
    containers=frozenset("""topic concept task reference glossentry glossgroup troubleshooting section
        example dlentry steps steps-unordered step substeps substep hazardstatement""".split()),
    units=frozenset("p li shortdesc cmd info stepresult note dd glossdef".split()),
    skip=frozenset("prolog titlealts related-links indexterm draft-comment".split()),
    num=(),
    heading=("title", "dt", "glossterm"),
    id_attrs=("id",),
    refs=(("xref", "href"), ("link", "href")),
    defs=("dd", "glossdef"),
    terms=("dt", "glossterm"),
    roles={"note@type=warning": "warning", "note@type=danger": "warning", "note@type=caution": "caution",
           "note": "note", "hazardstatement": "warning", "step": "procedure", "substep": "procedure"},
    suffixes=(".dita", ".xml"),
)

PROFILES: dict[str, XMLProfile] = {p.name: p for p in (USLM, AKN, S1000D, DITA)}
