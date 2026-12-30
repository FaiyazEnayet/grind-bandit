package com.grindbandit.calibration;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import java.util.ArrayList;
import java.util.List;

/**
 * Exact Java port of {@code grindbandit.calibration_diagnostics}.
 *
 * <p>Computes Brier score, clipped binary log-loss, expected calibration error
 * (ECE), maximum calibration error (MCE), equal-width reliability bins, and
 * Kish effective sample size diagnostics with strict input validation and
 * exact numerical parity ({@code <= 1e-12}) with Python.
 */
public final class CalibrationDiagnostics {

    public static final int DEFAULT_N_BINS = 10;
    public static final double DEFAULT_EPS = MathGuards.DEFAULT_LOG_LOSS_EPS;

    private CalibrationDiagnostics() {
    }

    /**
     * Mean squared probability error matching {@code compute_brier_score}.
     */
    public static double computeBrierScore(double[] probs, double[] outcomes) {
        MathGuards.requireProbabilities(probs, "probs");
        MathGuards.requireBinaryOutcomes(outcomes, probs.length, "outcomes");
        double total = 0.0;
        for (int i = 0; i < probs.length; i++) {
            double diff = probs[i] - outcomes[i];
            total += diff * diff;
        }
        return total / probs.length;
    }

    /**
     * Clipped binary cross-entropy loss matching {@code compute_log_loss}.
     */
    public static double computeLogLoss(double[] probs, double[] outcomes, double eps) {
        MathGuards.requireProbabilities(probs, "probs");
        MathGuards.requireBinaryOutcomes(outcomes, probs.length, "outcomes");
        MathGuards.requireOpenInterval(eps, 0.0, 0.5, "eps");
        double total = 0.0;
        for (int i = 0; i < probs.length; i++) {
            total += SpecialFunctions.binaryCrossEntropy(probs[i], outcomes[i], eps);
        }
        return total / probs.length;
    }

    public static double computeLogLoss(double[] probs, double[] outcomes) {
        return computeLogLoss(probs, outcomes, DEFAULT_EPS);
    }

    /**
     * Full calibration summary matching {@code evaluate_calibration}.
     */
    public static CalibrationSummary evaluateCalibration(
            double[] probs, double[] outcomes, int nBins, double eps) {
        MathGuards.requirePositiveInt(nBins, "nBins");
        MathGuards.requireProbabilities(probs, "probs");
        MathGuards.requireBinaryOutcomes(outcomes, probs.length, "outcomes");
        MathGuards.requireOpenInterval(eps, 0.0, 0.5, "eps");

        int n = probs.length;
        int[] counts = new int[nBins];
        double[] sumP = new double[nBins];
        double[] sumY = new double[nBins];

        for (int i = 0; i < n; i++) {
            double p = probs[i];
            double y = outcomes[i];
            int idx = Math.min((int) (p * nBins), nBins - 1);
            counts[idx]++;
            sumP[idx] += p;
            sumY[idx] += y;
        }

        List<ReliabilityBin> bins = new ArrayList<>();
        double ece = 0.0;
        double mce = 0.0;
        for (int idx = 0; idx < nBins; idx++) {
            int cnt = counts[idx];
            if (cnt == 0) {
                continue;
            }
            double lo = (double) idx / nBins;
            double hi = (double) (idx + 1) / nBins;
            double meanP = sumP[idx] / cnt;
            double meanY = sumY[idx] / cnt;
            double gap = Math.abs(meanP - meanY);
            ece += ((double) cnt / n) * gap;
            if (gap > mce) {
                mce = gap;
            }
            bins.add(new ReliabilityBin(idx, lo, hi, cnt, meanP, meanY, gap));
        }

        return new CalibrationSummary(
                n,
                computeBrierScore(probs, outcomes),
                computeLogLoss(probs, outcomes, eps),
                ece,
                mce,
                bins);
    }

    public static CalibrationSummary evaluateCalibration(double[] probs, double[] outcomes) {
        return evaluateCalibration(probs, outcomes, DEFAULT_N_BINS, DEFAULT_EPS);
    }

    /**
     * Kish effective sample size and clipping rate matching
     * {@code diagnose_importance_weights}.
     */
    public static WeightDiagnostics diagnoseImportanceWeights(double[] weights, Double clipMax) {
        MathGuards.requireNonEmpty(weights, "weights");
        for (int i = 0; i < weights.length; i++) {
            MathGuards.requireNonNegative(weights[i], "weights[" + i + "]");
        }
        int n = weights.length;
        int clipped = 0;
        double sumW = 0.0;
        double sumW2 = 0.0;
        double maxW = 0.0;

        if (clipMax != null) {
            double cap = MathGuards.requirePositive(clipMax, "clipMax");
            for (double w : weights) {
                double ew;
                if (w > cap) {
                    clipped++;
                    ew = cap;
                } else {
                    ew = w;
                }
                sumW += ew;
                sumW2 += ew * ew;
                if (ew > maxW) {
                    maxW = ew;
                }
            }
        } else {
            for (double w : weights) {
                sumW += w;
                sumW2 += w * w;
                if (w > maxW) {
                    maxW = w;
                }
            }
        }

        double ess = sumW2 > 0.0 ? (sumW * sumW) / sumW2 : 0.0;
        return new WeightDiagnostics(
                n,
                sumW / n,
                maxW,
                ess,
                ess / n,
                (double) clipped / n);
    }

    public static WeightDiagnostics diagnoseImportanceWeights(double[] weights) {
        return diagnoseImportanceWeights(weights, null);
    }
}
