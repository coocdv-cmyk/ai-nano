"""Pre-registered GRPO reward functions (EXP-O-PLAN §5-I5/I6, §8-O5).

The weights below are hypotheses frozen before O5 runs; changing them requires a new EXP record. The single most
important rule is encoded in ``compute_reward``: an ``infra_error`` (the verifier itself could not run — e.g. pytest
missing from the verifier interpreter, EXP-O-PLAN §3.2-P1) returns ``None`` and the rollout is dropped. Scoring an
infrastructure failure as a model failure silently trains on noise.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Optional

VERDICTS = ("correct", "wrong", "abstain", "infra_error")


@dataclass(frozen=True)
class RewardConfig:
    correct: float = 1.0
    wrong: float = -1.0
    abstain_on_answerable: float = -0.25
    abstain_on_unanswerable: float = 1.0
    fabricate_on_unanswerable: float = -2.0
    npv_penalty_per_number: float = 0.25
    npv_penalty_cap: float = 1.0
    format_penalty: float = 0.5
    length_lambda: float = 0.001
    length_penalty_cap: float = 0.5


@dataclass(frozen=True)
class Outcome:
    answerable: bool
    verdict: str  # one of VERDICTS
    unsupported_numbers: int = 0
    format_ok: bool = True
    tokens: int = 0
    token_budget: int = 0  # 0 disables the length term


@dataclass(frozen=True)
class RewardBreakdown:
    task: float
    npv: float
    format: float
    length: float

    @property
    def total(self) -> float:
        return self.task + self.npv + self.format + self.length

    def to_dict(self) -> dict:
        return asdict(self) | {"total": self.total}


def compute_reward(o: Outcome, cfg: RewardConfig = RewardConfig()) -> Optional[RewardBreakdown]:
    """Reward for one rollout, or ``None`` when the rollout must be excluded (infrastructure error)."""
    if o.verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {o.verdict!r}")
    if o.verdict == "infra_error":
        return None
    if o.answerable:
        task = {"correct": cfg.correct, "wrong": cfg.wrong, "abstain": cfg.abstain_on_answerable}[o.verdict]
    else:
        # On an unanswerable item any committed answer is a fabrication.
        task = cfg.abstain_on_unanswerable if o.verdict == "abstain" else cfg.fabricate_on_unanswerable
    npv = -min(cfg.npv_penalty_cap, cfg.npv_penalty_per_number * max(0, o.unsupported_numbers))
    fmt = 0.0 if o.format_ok else -cfg.format_penalty
    length = 0.0
    # Brevity is only rewarded on correct answers; otherwise short-and-wrong would beat long-and-right.
    if o.verdict == "correct" and o.token_budget > 0 and o.tokens > o.token_budget:
        length = -min(cfg.length_penalty_cap, cfg.length_lambda * (o.tokens - o.token_budget))
    return RewardBreakdown(task, npv, fmt, length)


_ABSTAIN_PATTERNS = [
    r"\bi (?:do not|don't) know\b", r"\bnot enough information\b", r"\binsufficient (?:information|data)\b",
    r"\bcannot be determined\b", r"\bcan't be determined\b", r"\bi am not sure\b", r"\bi'm not sure\b",
    r"\bthe file does not exist\b", r"\bno such (?:file|function|module|api)\b",
    r"لا أعرف", r"لا اعرف", r"مش عارف", r"مش متأكد", r"غير متأكد", r"المعطيات غير كافية", r"البيانات غير كافية",
    r"لا يمكن تحديد", r"الملف غير موجود", r"مش موجود",
]
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS), re.IGNORECASE)


def detect_abstention(text: str) -> bool:
    """Heuristic EN/AR abstention detector for the final answer.

    Prefer an explicit structured field (``{"abstain": true}``) in the trajectory format; this regex is the fallback
    and its false-positive rate must be measured on the dev split before O5.
    """
    return bool(_ABSTAIN_RE.search(text))


def group_advantages(rewards: list[Optional[RewardBreakdown]]) -> list[Optional[float]]:
    """GRPO group-relative advantages (reward - group mean) / group std; excluded rollouts stay ``None``."""
    vals = [r.total for r in rewards if r is not None]
    if not vals:
        return [None] * len(rewards)
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    std = var ** 0.5
    return [None if r is None else (0.0 if std == 0 else (r.total - mean) / std) for r in rewards]
