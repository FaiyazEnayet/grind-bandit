package com.grindbandit.inference;

import com.grindbandit.math.MathGuards;
import java.util.Arrays;

/**
 * Distribution-free split conformal prediction intervals and empirical coverage diagnostics.
 */
public final class ConformalPrediction {

    public record Interval(double lower, double upper, double width) {
    }

    public record CoverageReport(
            double targetCoverage,
            double empiricalCoverage,
            double meanWidth,
            double medianWidth,
            int count) {
    }

    private double quantileRadius;
    private boolean calibrated;

    public ConformalPrediction() {
    }

    public ConformalPrediction calibrate(double[] calTrue, double[] calPred, double alpha) {
        MathGuards.requireSameLength(calTrue, calPred, "calTrue", "calPred");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        int n = calTrue.length;
        double[] scores = new double[n];
        for (int i = 0; i < n; i++) {
            scores[i] = Math.abs(MathGuards.requireFinite(calTrue[i], "calTrue[" + i + "]")
                    - MathGuards.requireFinite(calPred[i], "calPred[" + i + "]"));
        }
        Arrays.sort(scores);
        int idx = (int) Math.ceil((n + 1.0) * (1.0 - alpha)) - 1;
        idx = Math.max(0, Math.min(n - 1, idx));
        this.quantileRadius = scores[idx];
        this.calibrated = true;
        return this;
    }

    public Interval predict(double pointPrediction) {
        if (!calibrated) {
            throw new IllegalStateException("ConformalPrediction has not been calibrated");
        }
        MathGuards.requireFinite(pointPrediction, "pointPrediction");
        return new Interval(pointPrediction - quantileRadius, pointPrediction + quantileRadius, 2.0 * quantileRadius);
    }

    public Interval[] predictAll(double[] pointPredictions) {
        Interval[] out = new Interval[pointPredictions.length];
        for (int i = 0; i < pointPredictions.length; i++) {
            out[i] = predict(pointPredictions[i]);
        }
        return out;
    }

    public double quantileRadius() {
        if (!calibrated) {
            throw new IllegalStateException("ConformalPrediction has not been calibrated");
        }
        return quantileRadius;
    }

    public static CoverageReport evaluateCoverage(double[] yTrue, Interval[] intervals, double targetCoverage) {
        if (yTrue.length != intervals.length || yTrue.length == 0) {
            throw new IllegalArgumentException("yTrue and intervals must be non-empty and equal length");
        }
        int covered = 0;
        double sumWidth = 0.0;
        double[] widths = new double[intervals.length];
        for (int i = 0; i < yTrue.length; i++) {
            if (yTrue[i] >= intervals[i].lower() && yTrue[i] <= intervals[i].upper()) {
                covered++;
            }
            widths[i] = intervals[i].width();
            sumWidth += widths[i];
        }
        Arrays.sort(widths);
        double med = widths[widths.length / 2];
        return new CoverageReport(
                targetCoverage,
                (double) covered / yTrue.length,
                sumWidth / yTrue.length,
                med,
                yTrue.length);
    }
}
