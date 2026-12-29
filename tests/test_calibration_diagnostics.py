"""Unit tests for calibration and importance-weight diagnostics."""

from __future__ import annotations

import math

import pytest

from grindbandit.calibration_diagnostics import (
    compute_brier_score,
    compute_log_loss,
    diagnose_importance_weights,
    evaluate_calibration,
)


def test_perfect_calibration_metrics() -> None:
    probs = [0.0, 0.0, 1.0, 1.0]
    outcomes = [0, 0, 1, 1]
    assert compute_brier_score(probs, outcomes) == 0.0
    assert compute_log_loss(probs, outcomes) < 1e-10
    summary = evaluate_calibration(probs, outcomes, n_bins=5)
    assert summary.ece == 0.0
    assert summary.mce == 0.0
    assert len(summary.bins) == 2


def test_ece_and_mce_match_manual_calculation() -> None:
    probs = [0.2, 0.2, 0.8, 0.8]
    outcomes = [0, 1, 1, 1]
    summary = evaluate_calibration(probs, outcomes, n_bins=5)
    assert math.isclose(summary.ece, 0.25)
    assert math.isclose(summary.mce, 0.30)


def test_importance_weight_diagnostics_and_clipping() -> None:
    diag = diagnose_importance_weights([1.0, 1.0, 1.0, 1.0])
    assert math.isclose(diag.effective_sample_size, 4.0)
    assert math.isclose(diag.ess_ratio, 1.0)
    assert diag.clipped_fraction == 0.0

    clipped = diagnose_importance_weights([1.0, 1.0, 10.0], clip_max=2.0)
    assert math.isclose(clipped.max_weight, 2.0)
    assert math.isclose(clipped.clipped_fraction, 1.0 / 3.0)
    assert 1.0 < clipped.effective_sample_size < 3.0


def test_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="real number"):
        compute_brier_score([True], [1])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="lie in \\[0, 1\\]"):
        evaluate_calibration([1.2], [1])

    with pytest.raises(ValueError, match="must be 0 or 1"):
        compute_log_loss([0.5], [2])

    with pytest.raises(ValueError, match="non-negative"):
        diagnose_importance_weights([-0.1, 1.0])

    with pytest.raises(ValueError, match="must match probs length"):
        compute_brier_score([0.2, 0.8], [1])
