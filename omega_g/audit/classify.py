"""Trial-balance account classification into financial-statement captions (EN/AR).

The classifier is a transparent baseline and a safety net for the model:

1. keyword phrases per caption (longer phrases weigh more; Arabic and English, normalised);
2. a memory of confirmed decisions (auditor or engine) matched by character 3-gram similarity — every correction an
   auditor makes is used on the very next account, with no retraining;
3. a normal-balance check (an asset caption on a credit balance is suspicious unless it is a contra account);
4. abstention: below the confidence or margin threshold the account goes to the model (with research) and then to
   the auditor. A wrong confident classification is worse than an honest "unsure".

Captions follow a generic IFRS-style layout; each jurisdiction/firm template maps them to its own lines.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from ..research.text import normalize, tokens

# caption: (statement, section, normal side, EN label, AR label, keyword phrases)
CAPTIONS: dict[str, tuple[str, str, str, str, str, tuple[str, ...]]] = {
    "cash_and_equivalents": ("BS", "current_assets", "D", "Cash and cash equivalents", "النقد وما في حكمه",
                             ("cash", "bank", "petty cash", "cash on hand", "نقديه", "نقد", "صندوق", "بنك",
                              "نقديه بالبنوك")),
    "trade_receivables": ("BS", "current_assets", "D", "Trade receivables", "ذمم مدينة تجارية",
                          ("receivable", "receivables", "debtors", "customers", "accounts receivable", "مدينون",
                           "عملاء", "ذمم مدينه", "اوراق قبض")),
    "inventories": ("BS", "current_assets", "D", "Inventories", "المخزون",
                    ("inventory", "inventories", "stock", "raw materials", "finished goods", "مخزون", "بضاعه",
                     "خامات")),
    "prepayments_other_receivables": ("BS", "current_assets", "D", "Prepayments and other receivables",
                                      "مصروفات مدفوعة مقدماً وذمم مدينة أخرى",
                                      ("prepaid", "prepayment", "prepayments", "advance to supplier", "deposit",
                                       "deposits", "other receivable", "مدفوعه مقدما", "دفعات مقدمه", "تامينات",
                                       "سلف موظفين")),
    "vat_receivable": ("BS", "current_assets", "D", "VAT recoverable", "ضريبة قيمة مضافة مستردة",
                       ("input vat", "vat recoverable", "vat receivable", "ضريبه المدخلات",
                        "ضريبه القيمه المضافه المسترده")),
    "ppe": ("BS", "noncurrent_assets", "D", "Property, plant and equipment", "الممتلكات والآلات والمعدات",
            ("property plant equipment", "equipment", "furniture", "motor vehicles", "vehicles", "computers",
             "machinery", "fixtures", "leasehold improvements", "accumulated depreciation", "اصول ثابته",
             "ممتلكات", "معدات", "الات", "اثاث", "سيارات", "مجمع اهلاك", "مجمع الاهلاك", "تحسينات مباني")),
    "intangibles": ("BS", "noncurrent_assets", "D", "Intangible assets", "الأصول غير الملموسة",
                    ("software", "goodwill", "intangible", "trademark", "licence", "license",
                     "accumulated amortisation", "accumulated amortization", "برامج", "شهره",
                     "اصول غير ملموسه", "مجمع استهلاك")),
    "right_of_use_assets": ("BS", "noncurrent_assets", "D", "Right-of-use assets", "أصول حق الاستخدام",
                            ("right of use", "rou asset", "حق استخدام")),
    "trade_payables": ("BS", "current_liabilities", "C", "Trade payables", "ذمم دائنة تجارية",
                       ("payable", "payables", "creditors", "suppliers", "accounts payable", "دائنون", "موردين",
                        "موردون", "ذمم دائنه", "اوراق دفع")),
    "accruals_other_payables": ("BS", "current_liabilities", "C", "Accruals and other payables",
                                "مصروفات مستحقة وذمم دائنة أخرى",
                                ("accrued", "accrual", "accruals", "other payables", "advance from customers",
                                 "مصروفات مستحقه", "مستحقه", "دفعات مقدمه من العملاء")),
    "vat_payable": ("BS", "current_liabilities", "C", "VAT payable", "ضريبة قيمة مضافة مستحقة",
                    ("output vat", "vat payable", "ضريبه المخرجات", "ضريبه القيمه المضافه المستحقه")),
    "corporate_tax_payable": ("BS", "current_liabilities", "C", "Corporate tax payable", "ضريبة الشركات المستحقة",
                              ("corporate tax payable", "income tax payable", "tax payable",
                               "ضريبه الدخل المستحقه", "ضريبه الشركات المستحقه")),
    "borrowings": ("BS", "noncurrent_liabilities", "C", "Borrowings", "القروض",
                   ("loan", "loans", "borrowing", "borrowings", "overdraft", "facility", "قرض", "قروض", "تسهيلات",
                    "سحب علي المكشوف")),
    "lease_liabilities": ("BS", "noncurrent_liabilities", "C", "Lease liabilities", "التزامات الإيجار",
                          ("lease liability", "lease liabilities", "التزامات الايجار", "التزام ايجار")),
    "end_of_service_benefits": ("BS", "noncurrent_liabilities", "C", "Employees' end-of-service benefits",
                                "مكافأة نهاية الخدمة للموظفين",
                                ("end of service", "eosb", "gratuity", "مكافاه نهايه الخدمه", "نهايه الخدمه")),
    "share_capital": ("BS", "equity", "C", "Share capital", "رأس المال",
                      ("share capital", "paid up capital", "capital", "راس المال", "راس مال")),
    "statutory_reserve": ("BS", "equity", "C", "Statutory reserve", "الاحتياطي القانوني",
                          ("statutory reserve", "legal reserve", "احتياطي قانوني", "احتياطي نظامي")),
    "retained_earnings": ("BS", "equity", "C", "Retained earnings", "الأرباح المحتجزة",
                          ("retained earnings", "accumulated losses", "ارباح مرحله", "ارباح محتجزه",
                           "خسائر متراكمه")),
    "partners_current_accounts": ("BS", "equity", "C", "Partners' current accounts", "الحسابات الجارية للشركاء",
                                  ("partner current", "partners current", "owner drawings", "drawings",
                                   "جاري الشركاء", "جاري الشريك", "مسحوبات")),
    "revenue": ("IS", "revenue", "C", "Revenue", "الإيرادات",
                ("sales", "revenue", "revenues", "turnover", "service income", "income from services", "مبيعات",
                 "ايرادات", "ايراد")),
    "cost_of_sales": ("IS", "cost_of_sales", "D", "Cost of sales", "تكلفة المبيعات",
                      ("cost of sales", "cost of goods sold", "cogs", "purchases", "direct cost", "direct costs",
                       "تكلفه المبيعات", "تكلفه البضاعه المباعه", "مشتريات", "تكاليف مباشره")),
    "employee_costs": ("IS", "operating_expenses", "D", "Staff costs", "تكاليف الموظفين",
                       ("salaries", "salary", "wages", "payroll", "staff costs", "رواتب", "اجور", "مرتبات")),
    "general_admin": ("IS", "operating_expenses", "D", "General and administrative expenses",
                      "مصروفات عمومية وإدارية",
                      ("rent", "utilities", "electricity", "water", "telephone", "insurance", "professional fees",
                       "audit fees", "office", "stationery", "licence fees", "ايجار", "كهرباء", "مياه", "اتصالات",
                       "تامين", "اتعاب", "مصروفات اداريه", "مصروفات عموميه", "قرطاسيه")),
    "selling_distribution": ("IS", "operating_expenses", "D", "Selling and distribution expenses",
                             "مصروفات بيع وتوزيع",
                             ("advertising", "marketing", "sales commission", "delivery", "distribution",
                              "اعلان", "اعلانات", "تسويق", "عمولات بيع", "توزيع")),
    "depreciation_amortisation": ("IS", "operating_expenses", "D", "Depreciation and amortisation",
                                  "الإهلاك والاستهلاك",
                                  ("depreciation expense", "depreciation", "amortisation", "amortization",
                                   "مصروف الاهلاك", "اهلاك", "مصروف الاستهلاك")),
    "finance_costs": ("IS", "finance_costs", "D", "Finance costs", "تكاليف التمويل",
                      ("interest expense", "bank charges", "finance cost", "finance costs", "فوائد مدينه",
                       "مصاريف بنكيه", "عمولات بنكيه", "تكاليف تمويل")),
    "other_income": ("IS", "other_income", "C", "Other income", "إيرادات أخرى",
                     ("other income", "interest income", "gain on disposal", "miscellaneous income",
                      "ايرادات اخري", "فوائد دائنه", "ارباح بيع")),
    "income_tax_expense": ("IS", "tax", "D", "Corporate tax expense", "مصروف ضريبة الشركات",
                           ("corporate tax expense", "income tax expense", "tax expense", "مصروف ضريبه")),
}
CONTRA_MARKERS = ("accumulated", "provision for", "allowance", "مجمع", "مخصص")


def _grams(text: str) -> set[str]:
    s = f"  {normalize(text)}  "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def _similarity(a: str, b: str) -> float:
    ga, gb = _grams(a), _grams(b)
    return len(ga & gb) / len(ga | gb) if ga and gb else 0.0


@dataclass
class ClassificationMemory:
    """Confirmed decisions (auditor > engine). Persisted as JSON; used before any keyword rule."""

    entries: list[dict] = field(default_factory=list)

    def add(self, account_name: str, caption: str, source: str = "auditor") -> None:
        if caption not in CAPTIONS:
            raise ValueError(f"unknown caption {caption!r}")
        self.entries.append({"name": account_name, "caption": caption, "source": source})

    def nearest(self, account_name: str) -> tuple[float, str | None, str | None]:
        """Best (similarity, caption, source). A remembered name of two or more words fully contained in the new
        name with at most two extra words ("Salaries payable" → "Salaries payable - December") scores 0.9."""
        best = (0.0, None, None)
        query = set(tokens(account_name))
        for e in self.entries:
            sim = _similarity(account_name, e["name"])
            remembered = set(tokens(e["name"]))
            if len(remembered) >= 2 and remembered <= query and len(query - remembered) <= 2:
                sim = max(sim, 0.9)
            weight = 1.0 if e["source"] == "auditor" else 0.9
            if sim * weight > best[0]:
                best = (sim * weight, e["caption"], e["source"])
        return best

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.entries, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ClassificationMemory":
        p = Path(path)
        return cls(json.loads(p.read_text(encoding="utf-8")) if p.is_file() else [])


@dataclass
class Classification:
    account: str
    caption: str | None
    confidence: float
    abstained: bool
    reasons: list[str] = field(default_factory=list)
    candidates: list[tuple[str, float]] = field(default_factory=list)


def _phrase_hits(name_tokens: list[str], phrase: str) -> int:
    ptoks = tokens(phrase)
    if not ptoks:
        return 0
    n = len(ptoks)
    for i in range(len(name_tokens) - n + 1):
        if name_tokens[i:i + n] == ptoks:
            return n
    return 0


def classify(account_name: str, balance: Decimal | None = None, memory: ClassificationMemory | None = None,
             min_confidence: float = 0.6, min_margin: float = 0.2, memory_threshold: float = 0.8) -> Classification:
    """Classify one account; ``balance`` is debit-positive (debit − credit) when known."""
    reasons: list[str] = []
    if memory is not None:
        sim, cap, src = memory.nearest(account_name)
        if cap is not None and sim >= memory_threshold:
            return Classification(account_name, cap, round(min(0.99, sim), 4), False,
                                  [f"memory match ({src}, similarity {sim:.2f})"], [(cap, round(sim, 4))])
    name_toks = tokens(account_name)
    scores: dict[str, float] = {}
    for cap, (_, _, _, _, _, phrases) in CAPTIONS.items():
        s = max((_phrase_hits(name_toks, p) for p in phrases), default=0)
        if s:
            scores[cap] = float(s)
    if not scores:
        return Classification(account_name, None, 0.0, True, ["no keyword or memory evidence"], [])
    is_contra = any(m in normalize(account_name) for m in CONTRA_MARKERS)
    if balance is not None and balance != 0:
        side = "D" if balance > 0 else "C"
        for cap in list(scores):
            normal = CAPTIONS[cap][2]
            if side != normal and not is_contra:
                scores[cap] *= 0.5
                reasons.append(f"{cap}: balance side {side} differs from normal side {normal}")
    total = sum(scores.values())
    ranked = sorted(((c, s / total) for c, s in scores.items()), key=lambda x: -x[1])
    top_cap, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    abstain = top < min_confidence or (top - second) < min_margin
    if abstain:
        reasons.append(f"ambiguous: top {top:.2f}, margin {top - second:.2f}")
    return Classification(account_name, None if abstain else top_cap, round(top, 4), abstain, reasons,
                          [(c, round(p, 4)) for c, p in ranked[:3]])
