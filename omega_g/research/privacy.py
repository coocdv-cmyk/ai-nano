"""Privacy gate for outgoing research queries.

Audit data is confidential. The model may search the web for *rules* ("IFRS 16 short-term lease exemption",
"UAE corporate tax small business relief") but never for *the client*. Every outgoing query passes this gate:
client names and identifiers block the query; amounts, IBANs, tax registration numbers, emails and phone numbers are
redacted. Rates ("9%"), years ("2026") and article numbers stay, because rule lookups need them.

Client names are matched on normalised *tokens*, never on raw substrings, so "Al-Noor", "AlNoor", "AL  NOOR" or a
name split by an invisible character all match "Al Noor Trading LLC". Matching fails closed: a client name with one
distinctive word blocks any query containing that word; a name with several distinctive words blocks a query that
contains two of them. Generic company words (LLC, trading, شركة …) are not distinctive. Add aliases and short names
to ``client_terms`` explicitly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import content_tokens, tokens

GENERIC_COMPANY_WORDS = frozenset("""llc l.l.c ltd limited co company companies corp corporation inc plc group holding
holdings trading trade traders est establishment fze fzco fzc fz llp partners partnership international general
services solutions enterprises industries شركه شركات مؤسسه مجموعه تجاره تجاريه للتجاره قابضه ذ م""".split())


def _distinctive(term: str) -> list[str]:
    return [t for t in tokens(term, keep_stopwords=True) if len(t) >= 3 and t not in GENERIC_COMPANY_WORDS]


def _names_client(query: str, term: str) -> bool:
    q_toks = tokens(query, keep_stopwords=True)
    t_toks = tokens(term, keep_stopwords=True)
    if not t_toks:
        return False
    n = len(t_toks)
    if any(q_toks[i:i + n] == t_toks for i in range(len(q_toks) - n + 1)):
        return True
    compact_q, compact_t = "".join(q_toks), "".join(t_toks)
    if len(compact_t) >= 4 and compact_t in compact_q:  # "AlNoor", "Al-Noor", hidden separators
        return True
    # The core name is the words before the first generic company word ("Al Noor" in "Al Noor Trading LLC");
    # written joined ("AlNoor") it is still the client.
    core = []
    for t in t_toks:
        if t in GENERIC_COMPANY_WORDS:
            break
        core.append(t)
    core_compact = "".join(core)
    if len(core) >= 2 and len(core_compact) >= 4 and core_compact in compact_q:
        return True
    distinct = _distinctive(term)
    if not distinct:
        return False
    # Whole-token match always; substring match only for long words, or short Arabic roots would block ordinary
    # vocabulary ("امل" inside "معامله").
    hits = sum(1 for d in set(distinct) if d in q_toks or (len(d) >= 5 and d in compact_q))
    return hits >= (1 if len(set(distinct)) == 1 else 2)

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
    for term in policy.client_terms:
        if _names_client(query, term):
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
