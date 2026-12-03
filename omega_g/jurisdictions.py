"""Jurisdiction packs — UAE first, then KSA, then Egypt (owner's rollout order).

Every fact carries its status and source. The model may state a fact as settled only if its status is
``verified_official``; ``verified_secondary`` must be stated with its source; ``to_verify`` facts must be researched
live (``omega_g.research``) before use. Rates and thresholds change: ``retrieved`` dates matter, and every pack is
re-verified before each release. Facts here were seen through web-search summaries on 2026-12-03; re-read the full
source page before relying on them in production.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

ROLLOUT = ("AE", "SA", "EG")
STATUSES = ("verified_official", "verified_secondary", "to_verify")


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    status: str
    source_url: str = ""
    retrieved: str = ""
    note: str = ""


_RETRIEVED = "2026-12-03"
_MOF_CT = "https://mof.gov.ae/en/news/uae-corporate-tax-to-bolster-future-economic-sustainability/"
_UAE_CT_PORTAL = "https://u.ae/en/information-and-services/finance-and-investment/taxation/corporate-tax"
_MOF_EINV = ("https://mof.gov.ae/en/news/ministry-of-finance-announces-the-issuance-of-two-ministerial-decisions-"
             "on-the-scope-of-obligations-and-the-timelines-for-implementing-the-electronic-invoicing-system-2/")
_KPMG_EINV = ("https://kpmg.com/us/en/taxnewsflash/news/2026/07/"
              "tnf-uae-phased-implementation-of-e-invoicing-beginning-january-1-2027.html")
_PWC_SA = "https://taxsummaries.pwc.com/saudi-arabia/corporate/other-taxes"
_PWC_EG = "https://taxsummaries.pwc.com/egypt/corporate/other-taxes"

PACKS: dict[str, dict[str, Fact]] = {
    "AE": {f.key: f for f in [
        Fact("currency", "AED", "to_verify", note="self-evident; still cite an official source in reports"),
        Fact("ct.rate", "9%", "verified_official", _MOF_CT, _RETRIEVED,
             "9% on taxable income above the threshold, 0% up to it; applies from June 2023"),
        Fact("ct.zero_rate_threshold", "AED 375,000", "verified_official", _MOF_CT, _RETRIEVED),
        Fact("ct.authority", "Federal Tax Authority (EmaraTax registration)", "verified_official", _UAE_CT_PORTAL,
             _RETRIEVED),
        Fact("ct.free_zone_non_qualifying_income", "9%", "verified_secondary", _UAE_CT_PORTAL, _RETRIEVED,
             "free-zone income that does not meet qualifying conditions is generally taxed at 9%"),
        Fact("vat.standard_rate", "5%", "to_verify", note="not confirmed by the 2026-12-03 search; verify on tax.gov.ae"),
        Fact("einvoicing.legal_basis", "Ministerial Decisions 243 and 244 of 2025", "verified_official", _MOF_EINV,
             _RETRIEVED),
        Fact("einvoicing.pilot_start", "2026-07-01", "verified_official", _MOF_EINV, _RETRIEVED,
             "pilot by invitation; voluntary adoption from the same date"),
        Fact("einvoicing.mandatory_phase1_start", "2027-01-01", "verified_secondary", _KPMG_EINV, _RETRIEVED,
             "phases tied to annual revenue; later phase dates still to verify"),
        Fact("reporting_framework", "IFRS", "to_verify"),
        Fact("weekend_days", "Saturday, Sunday", "to_verify", note="government week; private entities vary"),
    ]},
    "SA": {f.key: f for f in [
        Fact("currency", "SAR", "to_verify"),
        Fact("vat.standard_rate", "15%", "verified_secondary", _PWC_SA, _RETRIEVED, "15% since 1 July 2020"),
        Fact("vat.authority", "ZATCA", "verified_secondary", _PWC_SA, _RETRIEVED),
        Fact("zakat.rate", "2.5%", "verified_secondary", _PWC_SA, _RETRIEVED,
             "on the zakat base attributable to Saudi/GCC shareholders; Gregorian-year filers: 2.5778% on the base "
             "excluding net adjusted profit and 2.5% on net adjusted profit (fiscal years from 1 Jan 2024)"),
        Fact("reporting_framework", "IFRS as endorsed by SOCPA", "to_verify"),
        Fact("weekend_days", "Friday, Saturday", "to_verify"),
    ]},
    "EG": {f.key: f for f in [
        Fact("currency", "EGP", "to_verify"),
        Fact("vat.standard_rate", "14%", "verified_secondary", _PWC_EG, _RETRIEVED, "reduced 5% and zero rate exist"),
        Fact("vat.authority", "Egyptian Tax Authority", "verified_secondary", _PWC_EG, _RETRIEVED),
        Fact("reporting_framework", "Egyptian Accounting Standards", "to_verify"),
        Fact("weekend_days", "Friday, Saturday", "to_verify"),
    ]},
}

_WEEKDAY = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}


def fact(jurisdiction: str, key: str) -> Optional[Fact]:
    return PACKS.get(jurisdiction, {}).get(key)


def unverified(jurisdiction: str) -> list[str]:
    """Keys the model must research live before stating them."""
    return sorted(k for k, f in PACKS.get(jurisdiction, {}).items() if f.status == "to_verify")


def weekend_days(jurisdiction: str) -> tuple[int, ...]:
    f = fact(jurisdiction, "weekend_days")
    if f is None:
        raise KeyError(f"no weekend_days for {jurisdiction}")
    return tuple(_WEEKDAY[d.strip().lower()] for d in f.value.split(","))
