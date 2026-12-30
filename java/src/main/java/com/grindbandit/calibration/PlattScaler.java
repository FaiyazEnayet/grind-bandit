package com.grindbandit.calibration;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Post-hoc Platt scaling (logistic recalibration) and temperature scaling for
 * binary propensity diagnostics. Purely diagnostic: helps separate sharpness
 * issues from calibration shift in simulation audits.
 */
public final class PlattScaler {

    public record FitResult(
            double slope,
            double intercept,
            double logLossBefore,
            double logLossAfter,
            int iterations) {
    }

    private final double slope;
    private final double intercept;

    public PlattScaler(double slope, double intercept) {
        this.slope = MathGuards.requireFinite(slope, "slope");
        this.intercept = MathGuards.requireFinite(intercept, "intercept");
    }

    public double slope() {
        return slope;
    }

    public double intercept() {
        return intercept;
    }

    public double transform(double rawProb, double eps) {
        double pc = MathGuards.clamp(MathGuards.requireProbability(rawProb, "rawProb"), eps, 1.0 - eps);
        double logit = SpecialFunctions.logit(pc);
        return SpecialFunctions.sigmoid(slope * logit + intercept);
    }

    public double[] transformAll(double[] rawProbs, double eps) {
        MathGuards.requireProbabilities(rawProbs, "rawProbs");
        double[] out = new double[rawProbs.length];
        for (int i = 0; i < rawProbs.length; i++) {
            out[i] = transform(rawProbs[i], eps);
        }
        return out;
    }

    /**
     * Fits {@code p_cal = sigmoid(a * logit(p) + b)} by regularized Newton-Raphson
     * minimizing binary cross-entropy with a small L2 penalty on {@code (a - 1, b)}.
     */
    public static FitResult fit(double[] probs, double[] outcomes, int maxIterations, double eps) {
        MathGuards.requireProbabilities(probs, "probs");
        MathGuards.requireBinaryOutcomes(outcomes, probs.length, "outcomes");
        MathGuards.requirePositiveInt(maxIterations, "maxIterations");
        MathGuards.requireOpenInterval(eps, 0.0, 0.5, "eps");

        int n = probs.length;
        double[] logits = new double[n];
        for (int i = 0; i < n; i++) {
            logits[i] = SpecialFunctions.logit(MathGuards.clamp(probs[i], eps, 1.0 - eps));
        }

        double lossBefore = CalibrationDiagnostics.computeLogLoss(probs, outcomes, eps);
        double a = 1.0;
        double b = 0.0;
        double reg = 1e-4;
        int iter = 0;
        for (; iter < maxIterations; iter++) {
            double gA = reg * (a - 1.0);
            double gB = reg * b;
            double hAA = reg;
            double hAB = 0.0;
            double hBB = reg;
            for (int i = 0; i < n; i++) {
                double p = SpecialFunctions.sigmoid(a * logits[i] + b);
                double diff = p - outcomes[i];
                double w = Math.max(p * (1.0 - p), 1e-9);
                gA += diff * logits[i];
                gB += diff;
                hAA += w * logits[i] * logits[i];
                hAB += w * logits[i];
                hBB += w;
            }
            double det = hAA * hBB - hAB * hAB;
            if (Math.abs(det) < 1e-12) {
                break;
            }
            double stepA = (hBB * gA - hAB * gB) / det;
            double stepB = (hAA * gB - hAB * gA) / det;
            a -= MathGuards.clamp(stepA, -2.0, 2.0);
            b -= MathGuards.clamp(stepB, -2.0, 2.0);
            if (Math.hypot(stepA, stepB) < 1e-8) {
                iter++;
                break;
            }
        }
        PlattScaler scaler = new PlattScaler(a, b);
        double[] recalibrated = scaler.transformAll(probs, eps);
        double lossAfter = CalibrationDiagnostics.computeLogLoss(recalibrated, outcomes, eps);
        return new FitResult(a, b, lossBefore, lossAfter, iter);
    }

    public static FitResult fit(double[] probs, double[] outcomes) {
        return fit(probs, outcomes, 50, CalibrationDiagnostics.DEFAULT_EPS);
    }
}
