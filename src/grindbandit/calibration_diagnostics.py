"""Calibration and importance-weight diagnostics for bandit logs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence


def _validate_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_probabilities(probs: Sequence[float], name: str = "probs") -> list[float]:
    if not probs:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    for idx, p in enumerate(probs):
        fp = _validate_real(p, f"{name}[{idx}]")
        if fp < 0.0 or fp > 1.0:
            raise ValueError(f"{name}[{idx}] must lie in [0, 1], got {fp}")
        out.append(fp)
    return out


def _validate_binary_outcomes(outcomes: Sequence[float | int], expected_len: int) -> list[float]:
    if len(outcomes) != expected_len:
        raise ValueError(
            f"outcomes length ({len(outcomes)}) must match probs length ({expected_len})"
        )
    out: list[float] = []
    for idx, y in enumerate(outcomes):
        fy = _validate_real(y, f"outcomes[{idx}]")
        if fy not in (0.0, 1.0):
            raise ValueError(f"outcomes[{idx}] must be 0 or 1, got {fy}")
        out.append(fy)
    return out


@dataclass(frozen=True)
class ReliabilityBin:
    """Single bin of a reliability diagram."""

    bin_index: int
    lower: float
    upper: float
    count: int
    mean_predicted: float
    mean_observed: float
    abs_gap: float


@dataclass(frozen=True)
class CalibrationSummary:
    """Calibration metrics for binary outcome probability predictions."""

    n_samples: int
    brier_score: float
    log_loss: float
    ece: float
    mce: float
    bins: tuple[ReliabilityBin, ...]


@dataclass(frozen=True)
class WeightDiagnostics:
    """Effective sample size and clipping summary for importance weights."""

    n_samples: int
    mean_weight: float
    max_weight: float
    effective_sample_size: float
    ess_ratio: float
    clipped_fraction: float


def compute_brier_score(probs: Sequence[float], outcomes: Sequence[float | int]) -> float:
    """Compute mean squared probability error."""
    ps = _validate_probabilities(probs)
    ys = _validate_binary_outcomes(outcomes, len(ps))
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)


def compute_log_loss(
    probs: Sequence[float],
    outcomes: Sequence[float | int],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute clipped binary cross-entropy loss."""
    ps = _validate_probabilities(probs)
    ys = _validate_binary_outcomes(outcomes, len(ps))
    feps = _validate_real(eps, "eps")
    if feps <= 0.0 or feps >= 0.5:
        raise ValueError(f"eps must be in (0, 0.5), got {feps}")
    total = 0.0
    for p, y in zip(ps, ys):
        pc = min(max(p, feps), 1.0 - feps)
        total += -(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc))
    return total / len(ps)


def evaluate_calibration(
    probs: Sequence[float],
    outcomes: Sequence[float | int],
    *,
    n_bins: int = 10,
    eps: float = 1e-12,
) -> CalibrationSummary:
    """Compute Brier score, log-loss, ECE, MCE, and equal-width reliability bins."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    ps = _validate_probabilities(probs)
    ys = _validate_binary_outcomes(outcomes, len(ps))
    n = len(ps)

    buckets: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in zip(ps, ys):
        idx = min(int(p * n_bins), n_bins - 1)
        buckets[idx].append((p, y))

    bins: list[ReliabilityBin] = []
    ece = 0.0
    mce = 0.0
    for idx, items in enumerate(buckets):
        lo = idx / n_bins
        hi = (idx + 1) / n_bins
        if not items:
            continue
        cnt = len(items)
        mean_p = sum(p for p, _ in items) / cnt
        mean_y = sum(y for _, y in items) / cnt
        gap = abs(mean_p - mean_y)
        ece += (cnt / n) * gap
        if gap > mce:
            mce = gap
        bins.append(
            ReliabilityBin(
                bin_index=idx,
                lower=lo,
                upper=hi,
                count=cnt,
                mean_predicted=mean_p,
                mean_observed=mean_y,
                abs_gap=gap,
            )
        )

    return CalibrationSummary(
        n_samples=n,
        brier_score=compute_brier_score(ps, ys),
        log_loss=compute_log_loss(ps, ys, eps=eps),
        ece=ece,
        mce=mce,
        bins=tuple(bins),
    )


def diagnose_importance_weights(
    weights: Sequence[float],
    *,
    clip_max: float | None = None,
) -> WeightDiagnostics:
    """Compute Kish effective sample size and clipping rate for IPS weights."""
    if not weights:
        raise ValueError("weights must be non-empty")
    ws: list[float] = []
    for idx, w in enumerate(weights):
        fw = _validate_real(w, f"weights[{idx}]")
        if fw < 0.0:
            raise ValueError(f"weights[{idx}] must be non-negative, got {fw}")
        ws.append(fw)

    clipped = 0
    if clip_max is not None:
        cap = _validate_real(clip_max, "clip_max")
        if cap <= 0.0:
            raise ValueError(f"clip_max must be positive, got {cap}")
        effective_ws: list[float] = []
        for w in ws:
            if w > cap:
                clipped += 1
                effective_ws.append(cap)
            else:
                effective_ws.append(w)
    else:
        effective_ws = ws

    n = len(effective_ws)
    sum_w = sum(effective_ws)
    sum_w2 = sum(w * w for w in effective_ws)
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0

    return WeightDiagnostics(
        n_samples=n,
        mean_weight=sum_w / n,
        max_weight=max(effective_ws),
        effective_sample_size=ess,
        ess_ratio=ess / n,
        clipped_fraction=clipped / n,
    )
