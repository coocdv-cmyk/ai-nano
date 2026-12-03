"""Privacy gate for outgoing research queries.

Audit data is confidential. The model may search the web for *rules* ("IFRS 16 short-term lease exemption",
"UAE corporate tax small business relief") but never for *the client*. Every outgoing query passes this gate:
client names and identifiers block the query; amounts, IBANs, tax registration numbers, emails and phone numbers are
redacted. Rates ("9%"), years ("2026") and article numbers stay, because rule lookups need them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import content_tokens, normalize

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,8}(?:\s?[A-Z0-9]{1,4})?\b")),
    ("long_id", re.compile(r"\b\d{9,}\b")),  # TRN (15 digits), CR numbers, account numbers
    ("phone", re.compile(r"(?<![\w+])(?:\+|00)\d[\d\s-]{7,16}\d")),
    ("amount", re.compile(r"(?i)(?:aed|usd|sar|egp|درهم|ريال|جنيه|dhs?)\s?\d[\d,]*(?:\.\d+)?"
                          r"|\d[\d,]*(?:\.\d+)?\s?(?:aed|usd|sar|egp|درهم|ريال|جنيه|dhs?)\b")),
    ("big_number", re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w.])|(?<![\w.%])\d{5,}(?:\.\d+)?(?![\w%])")),
]
_YEAR = re.compile(r"^(19|20)\d{2}$")


@dataclass
class PrivacyPolicy:
    client_terms: list[str] = field(default_factory=list)  # client/entity names, brands, people, TRNs
    redact_amounts: bool = True


@dataclass
class PrivacyResult:
    allowed: bool
    query: str
    redactions: list[str] = field(default_factory=list)
    reason: str = ""


def sanitize(query: str, policy: PrivacyPolicy) -> PrivacyResult:
    norm_q = normalize(query)
    for term in policy.client_terms:
        t = normalize(term).strip()
        if t and t in norm_q:
            return PrivacyResult(False, "", [f"client_term:{term}"], "query names the client; rephrase as a rule")
    out, redactions = query, []
    for kind, pat in _PATTERNS:
        if kind in ("amount", "big_number") and not policy.redact_amounts:
            continue
        for m in list(pat.finditer(out)):
            text = m.group(0)
            if kind == "big_number" and _YEAR.match(text):
                continue
            redactions.append(f"{kind}:{text}")
        out = pat.sub(lambda m: m.group(0) if (kind == "big_number" and _YEAR.match(m.group(0))) else f"<{kind}>", out)
    # Placeholders and bare numbers are not searchable content.
    useful = content_tokens(re.sub(r"<\w+>", " ", out))
    if len(useful) < 2:
        return PrivacyResult(False, "", redactions, "nothing searchable left after redaction")
    return PrivacyResult(True, " ".join(out.split()), redactions)
