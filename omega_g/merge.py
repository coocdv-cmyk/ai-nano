"""Weight merging on state dicts — zero-cost, CPU-only (EXP-O-PLAN §5-I15).

All functions take ``{tensor_name: numpy.ndarray}`` dicts that share a base model (same names and shapes):

- ``linear``          weighted average of models
- ``task_arithmetic`` base + Σ λᵢ·(θᵢ − base)
- ``ties``            trim each task vector to its top-``density`` magnitudes, elect a sign per parameter by
                      summed mass, average only the agreeing deltas (Yadav et al., TIES-Merging, 2023)
- ``dare``            randomly drop a fraction ``p`` of each delta and rescale the rest by 1/(1−p) before merging
                      (Yu et al., "Language Models are Super Mario", 2023)

These are reference implementations for testing and for small tensors. For a full Gemma 4 E2B checkpoint, stream
tensors one by one from ``safetensors`` (or use mergekit) so peak RAM stays near one tensor, not one model.
Every merged checkpoint is a candidate like any other: it must pass the sealed benchmarks and the forgetting guard.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

StateDict = dict


def _check(base: StateDict, models: Sequence[StateDict]) -> None:
    keys = set(base)
    for i, m in enumerate(models):
        if set(m) != keys:
            raise ValueError(f"model {i} has different tensor names than the base")
        for k in keys:
            if m[k].shape != base[k].shape:
                raise ValueError(f"model {i} tensor {k!r} shape {m[k].shape} != base {base[k].shape}")


def linear(models: Sequence[StateDict], weights: Optional[Sequence[float]] = None) -> StateDict:
    if not models:
        raise ValueError("need at least one model")
    _check(models[0], models[1:])
    w = np.asarray(weights if weights is not None else [1.0] * len(models), dtype=np.float64)
    w = w / w.sum()
    return {k: sum(wi * m[k].astype(np.float64) for wi, m in zip(w, models)).astype(models[0][k].dtype)
            for k in models[0]}


def task_vectors(base: StateDict, models: Sequence[StateDict]) -> list[StateDict]:
    _check(base, models)
    return [{k: m[k].astype(np.float64) - base[k].astype(np.float64) for k in base} for m in models]


def task_arithmetic(base: StateDict, models: Sequence[StateDict], scales: Optional[Sequence[float]] = None) -> StateDict:
    tvs = task_vectors(base, models)
    scales = scales if scales is not None else [1.0] * len(models)
    return {k: (base[k].astype(np.float64) + sum(s * tv[k] for s, tv in zip(scales, tvs))).astype(base[k].dtype)
            for k in base}


def _trim(delta: np.ndarray, density: float) -> np.ndarray:
    if density >= 1.0:
        return delta
    flat = np.abs(delta).ravel()
    k = int(np.ceil(density * flat.size))
    if k <= 0:
        return np.zeros_like(delta)
    thresh = np.partition(flat, flat.size - k)[flat.size - k]
    return np.where(np.abs(delta) >= thresh, delta, 0.0)


def _ties_combine(deltas: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(deltas)
    sign = np.sign(stack.sum(axis=0))
    agree = (np.sign(stack) == sign) & (stack != 0)
    count = agree.sum(axis=0)
    total = np.where(agree, stack, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), 0.0)


def ties(base: StateDict, models: Sequence[StateDict], density: float = 0.2, scale: float = 1.0) -> StateDict:
    tvs = task_vectors(base, models)
    out = {}
    for k in base:
        merged = _ties_combine([_trim(tv[k], density) for tv in tvs])
        out[k] = (base[k].astype(np.float64) + scale * merged).astype(base[k].dtype)
    return out


def dare(base: StateDict, models: Sequence[StateDict], drop_rate: float = 0.9, seed: int = 0,
         combine: str = "mean", scale: float = 1.0) -> StateDict:
    """DARE drop-and-rescale, then ``combine`` = "mean" (task average) or "ties" (sign election)."""
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must be in [0, 1)")
    rng = np.random.default_rng(seed)
    tvs = task_vectors(base, models)
    out = {}
    for k in base:
        deltas = []
        for tv in tvs:
            keep = rng.random(tv[k].shape) >= drop_rate
            deltas.append(np.where(keep, tv[k] / (1.0 - drop_rate), 0.0))
        merged = _ties_combine(deltas) if combine == "ties" else np.mean(np.stack(deltas), axis=0)
        out[k] = (base[k].astype(np.float64) + scale * merged).astype(base[k].dtype)
    return out
