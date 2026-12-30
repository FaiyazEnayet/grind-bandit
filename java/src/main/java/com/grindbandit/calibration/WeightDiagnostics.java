package com.grindbandit.calibration;

/**
 * Effective sample size and clipping summary for importance weights, matching
 * {@code calibration_diagnostics.WeightDiagnostics}.
 */
public record WeightDiagnostics(
        int nSamples,
        double meanWeight,
        double maxWeight,
        double effectiveSampleSize,
        double essRatio,
        double clippedFraction) {
}
