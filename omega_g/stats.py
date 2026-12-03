"""Exact interval estimates and tests used by every EXP-O claim.

Pure standard library. A benchmark number without an interval is not a claim (EXP-O-PLAN §6.1).
"""

from __future__ import annotations

import math
from statistics import NormalDist


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(math.exp(_log_binom_pmf(i, n, p)) for i in range(k + 1)))


def _bisect(f, lo: float, hi: float, iters: int = 200) -> float:
    """Root of a monotone function on [lo, hi]."""
    flo = f(lo)
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        fmid = f(mid)
        if (fmid > 0) == (flo > 0):
            lo, flo = mid, fmid
        else:
            hi = mid
    return (lo + hi) / 2.0


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) interval for a binomial proportion."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    half = alpha / 2.0
    lo = 0.0 if k == 0 else _bisect(lambda p: (1.0 - binom_cdf(k - 1, n, p)) - half, 0.0, 1.0)
    hi = 1.0 if k == n else _bisect(lambda p: binom_cdf(k, n, p) - half, 0.0, 1.0)
    return lo, hi


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval; better behaved than the normal interval for small n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    phat = k / n
    denom = 1.0 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    margin = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for paired outcomes.

    ``b`` = items the baseline solved and the candidate did not; ``c`` = the reverse.
    """
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * binom_cdf(min(b, c), n, 0.5))


def sample_size_two_proportions(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-group n to detect p1 vs p2 (unpaired, two-sided, pooled-variance formula)."""
    if not (0 < p1 < 1 and 0 < p2 < 1) or p1 == p2:
        raise ValueError("need two different proportions strictly between 0 and 1")
    nd = NormalDist()
    za = nd.inv_cdf(1 - alpha / 2)
    zb = nd.inv_cdf(power)
    pbar = (p1 + p2) / 2
    num = za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil((num / (p1 - p2)) ** 2)


def error_reduction(base_correct: int, base_n: int, new_correct: int, new_n: int) -> float:
    """How many times fewer errors the candidate makes (base error rate / new error rate).

    Returns ``math.inf`` when the candidate makes no errors and the baseline makes some.
    This is the honest way to say "N times better" on a bounded metric (EXP-O-PLAN §6.4).
    """
    base_err = 1 - base_correct / base_n
    new_err = 1 - new_correct / new_n
    if new_err == 0:
        return math.inf if base_err > 0 else 1.0
    return base_err / new_err


def summarize(k: int, n: int, alpha: float = 0.05) -> dict:
    """Machine-readable record for ``results.json``."""
    lo, hi = clopper_pearson(k, n, alpha)
    return {"k": k, "n": n, "rate": round(k / n, 6), "ci_method": "clopper-pearson",
            "alpha": alpha, "ci_low": round(lo, 6), "ci_high": round(hi, 6)}
