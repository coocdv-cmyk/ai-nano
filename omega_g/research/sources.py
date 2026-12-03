"""Source reliability tiers per jurisdiction.

Tier 1  official: legislation, ministries, tax authorities, regulators (``*.gov.ae``, ``*.gov.sa``, ``*.gov.eg``)
Tier 2  standard setters and professional publications (IFRS Foundation, IAASB, IFAC, Big-4 tax guides)
Tier 3  established press
Tier 4  everything else (blogs, vendors, forums) — usable as a lead, never as proof on its own

The registry is policy, not truth: the owner reviews it before production and extends it per country (UAE first,
then KSA, then Egypt). Unknown domains are tier 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

TIER_OFFICIAL, TIER_STANDARD, TIER_PRESS, TIER_OTHER = 1, 2, 3, 4

# registrable domain -> (tier, jurisdictions or ("*",), label)
REGISTRY: dict[str, tuple[int, tuple[str, ...], str]] = {
    # UAE
    "mof.gov.ae": (1, ("AE",), "UAE Ministry of Finance"),
    "tax.gov.ae": (1, ("AE",), "UAE Federal Tax Authority"),
    "u.ae": (1, ("AE",), "UAE Government portal"),
    "uaelegislation.gov.ae": (1, ("AE",), "UAE legislation portal"),
    # KSA
    "zatca.gov.sa": (1, ("SA",), "Zakat, Tax and Customs Authority"),
    "misa.gov.sa": (1, ("SA",), "Ministry of Investment"),
    "socpa.org.sa": (1, ("SA",), "Saudi Organization for Chartered and Professional Accountants"),
    # Egypt
    "eta.gov.eg": (1, ("EG",), "Egyptian Tax Authority"),
    "fra.gov.eg": (1, ("EG",), "Financial Regulatory Authority"),
    # standard setters (global)
    "ifrs.org": (2, ("*",), "IFRS Foundation"),
    "iaasb.org": (2, ("*",), "IAASB"),
    "ifac.org": (2, ("*",), "IFAC"),
    # professional firms (global)
    "pwc.com": (2, ("*",), "PwC"),
    "kpmg.com": (2, ("*",), "KPMG"),
    "deloitte.com": (2, ("*",), "Deloitte"),
    "ey.com": (2, ("*",), "EY"),
    "bdo.global": (2, ("*",), "BDO"),
    "grantthornton.global": (2, ("*",), "Grant Thornton"),
    "crowe.com": (2, ("*",), "Crowe"),
    # press
    "gulfnews.com": (3, ("AE",), "Gulf News"),
    "thenationalnews.com": (3, ("AE",), "The National"),
    "arabianbusiness.com": (3, ("*",), "Arabian Business"),
    "reuters.com": (3, ("*",), "Reuters"),
}
_GOV_SUFFIX = {"gov.ae": "AE", "gov.sa": "SA", "gov.eg": "EG"}
_TWO_LEVEL = {"gov.ae", "gov.sa", "gov.eg", "org.sa", "com.sa", "net.sa", "edu.sa", "co.ae", "ac.ae", "org.ae",
              "com.eg", "org.eg", "edu.eg", "co.uk", "org.uk", "ac.uk", "com.au"}


def registrable_domain(host: str) -> str:
    """Approximate registrable domain (eTLD+1) using a small public-suffix list for the target region."""
    labels = host.lower().rstrip(".").split(".")
    if labels and labels[0] == "www":
        labels = labels[1:]
    if len(labels) >= 3 and ".".join(labels[-2:]) in _TWO_LEVEL:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else ".".join(labels)


@dataclass(frozen=True)
class SourceInfo:
    url: str
    host: str
    domain: str  # registrable domain — the unit of independence
    tier: int
    label: str
    in_jurisdiction: bool


def classify(url: str, jurisdiction: str) -> SourceInfo:
    host = (urlsplit(url).hostname or "").lower()
    labels = host.split(".")
    # A registry match on the host itself or any parent ("tax.gov.ae" before "gov.ae") wins.
    for i in range(len(labels) - 1):
        cand = ".".join(labels[i:])
        if cand in REGISTRY:
            tier, juris, label = REGISTRY[cand]
            return SourceInfo(url, host, cand, tier, label, "*" in juris or jurisdiction in juris)
    reg = registrable_domain(host)
    for suffix, country in _GOV_SUFFIX.items():
        if host == suffix or host.endswith("." + suffix):
            return SourceInfo(url, host, reg, TIER_OFFICIAL, f"government ({country})", country == jurisdiction)
    return SourceInfo(url, host, reg, TIER_OTHER, "unclassified", False)
