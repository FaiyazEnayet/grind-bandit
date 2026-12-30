package com.grindbandit.metrics;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;

/**
 * Regression error and goodness-of-fit metrics for reward model diagnostics.
 */
public final class RegressionMetrics {

    public record RegressionSummary(
            double mae,
            double mse,
            double rmse,
            double rSquared,
            double maxError,
            double medianAbsError,
            double meanBias,
            int count) {
    }

    private RegressionMetrics() {
    }

    public static RegressionSummary evaluate(double[] yTrue, double[] yPred) {
        MathGuards.requireSameLength(yTrue, yPred, "yTrue", "yPred");
        int n = yTrue.length;
        double sumAbs = 0.0;
        double sumSq = 0.0;
        double sumBias = 0.0;
        double maxErr = 0.0;
        double[] absErr = new double[n];
        double yMean = DescriptiveStats.mean(yTrue);
        double ssTot = 0.0;
        for (int i = 0; i < n; i++) {
            double yt = MathGuards.requireFinite(yTrue[i], "yTrue[" + i + "]");
            double yp = MathGuards.requireFinite(yPred[i], "yPred[" + i + "]");
            double err = yp - yt;
            double ae = Math.abs(err);
            absErr[i] = ae;
            sumAbs += ae;
            sumSq += err * err;
            sumBias += err;
            maxErr = Math.max(maxErr, ae);
            double dy = yt - yMean;
            ssTot += dy * dy;
        }
        double mse = sumSq / n;
        double r2 = ssTot <= 1e-18 ? 0.0 : 1.0 - (sumSq / ssTot);
        return new RegressionSummary(
                sumAbs / n,
                mse,
                Math.sqrt(mse),
                r2,
                maxErr,
                DescriptiveStats.median(absErr),
                sumBias / n,
                n);
    }

    public static double huberLoss(double[] yTrue, double[] yPred, double delta) {
        MathGuards.requireSameLength(yTrue, yPred, "yTrue", "yPred");
        MathGuards.requirePositive(delta, "delta");
        double sum = 0.0;
        for (int i = 0; i < yTrue.length; i++) {
            double ae = Math.abs(yPred[i] - yTrue[i]);
            if (ae <= delta) {
                sum += 0.5 * ae * ae;
            } else {
                sum += delta * (ae - 0.5 * delta);
            }
        }
        return sum / yTrue.length;
    }

    public static double pinballLoss(double[] yTrue, double[] yPred, double quantile) {
        MathGuards.requireSameLength(yTrue, yPred, "yTrue", "yPred");
        MathGuards.requireOpenInterval(quantile, 0.0, 1.0, "quantile");
        double sum = 0.0;
        for (int i = 0; i < yTrue.length; i++) {
            double diff = yTrue[i] - yPred[i];
            sum += diff >= 0.0 ? quantile * diff : (quantile - 1.0) * diff;
        }
        return sum / yTrue.length;
    }
}
