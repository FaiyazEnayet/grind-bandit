package com.grindbandit.calibration;

/**
 * Single equal-width bin of a reliability diagram, matching
 * {@code calibration_diagnostics.ReliabilityBin}.
 */
public record ReliabilityBin(
        int binIndex,
        double lower,
        double upper,
        int count,
        double meanPredicted,
        double meanObserved,
        double absGap) {
}
