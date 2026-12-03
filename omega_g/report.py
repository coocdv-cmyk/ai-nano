"""Skeleton reports: outline -> per-claim grounding gate -> assembly (A4-1 MVP).

A large report is never generated in one shot. Each claim is gated on its own with the same
grounding + NPV gate used at runtime; only accepted claims are assembled. A rejected claim can be
retried up to ``k`` times by the caller before it is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .research.evidence import Evidence
from .research.grounding import check_answer


@dataclass(frozen=True)
class Claim:
    section: str
    text: str


def outline(sections: Iterable[str]) -> list[dict]:
    """Minimal skeleton: section titles with an empty claim list to fill one point at a time."""
    return [{"section": s, "claims": []} for s in sections]


def build(title: str, claims: Iterable[Claim], evidence: dict[int, Evidence] | None = None,
          tool_outputs: dict[int, str] | None = None, k: int = 2) -> dict:
    evidence, tool_outputs = evidence or {}, tool_outputs or {}
    accepted, rejected = [], []
    for c in claims:
        rep = check_answer(c.text, evidence, tool_outputs)
        row = {"section": c.section, "text": c.text, "ok": rep.ok,
               "failures": rep.to_dict()["failures"], "npv_unsupported": rep.npv_unsupported}
        (accepted if rep.ok else rejected).append(row)

    lines = [f"# {title}", ""]
    for section in dict.fromkeys(r["section"] for r in accepted):
        lines.append(f"## {section}")
        lines.append("")
        for row in accepted:
            if row["section"] == section:
                lines.append(f"- {row['text']}")
        lines.append("")
    return {"ok": not rejected, "accepted": accepted, "rejected": rejected, "k": k,
            "report": "\n".join(lines).rstrip() + "\n",
            "condition": "per-claim grounding gate; k retries allowed by caller; no unreferenced claim assembled"}
