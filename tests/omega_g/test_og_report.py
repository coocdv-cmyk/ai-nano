from omega_g.report import Claim, build, outline
from omega_g.research.evidence import Evidence
from omega_g.research.sources import SourceInfo

SRC = SourceInfo(url="https://tax.gov.ae/vat", host="tax.gov.ae", domain="gov.ae", tier=1,
                 label="UAE FTA", in_jurisdiction=True)
EV = {1: Evidence(id=1, url=SRC.url, source=SRC,
                  passage="The standard VAT rate in the UAE is 5 percent from 2018.", score=1.0,
                  doc_sha256="a" * 64, retrieved_at="2026-12-03", title="VAT notice")}


def test_outline_is_a_skeleton():
    assert outline(["Summary", "Findings"]) == [
        {"section": "Summary", "claims": []}, {"section": "Findings", "claims": []}]


def test_build_assembles_only_grounded_claims():
    good = Claim("Findings", "The standard VAT rate in the UAE is 5 percent [1].")
    bad = Claim("Findings", "The standard VAT rate in the UAE is 7 percent [1].")
    rep = build("Audit report", [good, bad], evidence=EV, k=2)
    assert len(rep["accepted"]) == 1 and len(rep["rejected"]) == 1
    assert rep["ok"] is False
    assert "5 percent [1]" in rep["report"]
    assert "7 percent [1]" not in rep["report"]
    assert rep["rejected"][0]["failures"]
