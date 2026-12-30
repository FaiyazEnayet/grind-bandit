package com.grindbandit.calibration;

import java.util.List;

/**
 * Calibration metrics summary matching {@code calibration_diagnostics.CalibrationSummary}.
 */
public record CalibrationSummary(
        int nSamples,
        double brierScore,
        double logLoss,
        double ece,
        double mce,
        List<ReliabilityBin> bins) {

    public CalibrationSummary {
        bins = bins == null ? List.of() : List.copyOf(bins);
    }
}
