package com.grindbandit.ope;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;

/**
 * Variance decomposition for doubly robust and importance-weighted estimators
 * separating direct-model residual variance, weight variance, and outcome variance.
 */
public final class VarianceDecomposition {

    public record DecompositionReport(
            double totalVariance,
            double residualVariance,
            double weightedResidualVariance,
            double dmValueVariance,
            double varianceReductionRatio,
            double effectiveVarianceInflation) {
    }

    private VarianceDecomposition() {
    }

    public static DecompositionReport analyzeDr(
            double[] weights,
            double[] rewards,
            double[] qLogged,
            double[] qTarget) {
        MathGuards.requireSameLength(weights, rewards, "weights", "rewards");
        MathGuards.requireSameLength(weights, qLogged, "weights", "qLogged");
        MathGuards.requireSameLength(weights, qTarget, "weights", "qTarget");
        int n = weights.length;
        double[] drTerms = new double[n];
        double[] residuals = new double[n];
        double[] weightedRes = new double[n];
        double[] ipsTerms = new double[n];
        double sumW2 = 0.0;
        double sumW = 0.0;
        for (int i = 0; i < n; i++) {
            double w = MathGuards.requireNonNegative(weights[i], "weights[" + i + "]");
            double r = MathGuards.requireFinite(rewards[i], "rewards[" + i + "]");
            double ql = MathGuards.requireFinite(qLogged[i], "qLogged[" + i + "]");
            double qt = MathGuards.requireFinite(qTarget[i], "qTarget[" + i + "]");
            double res = r - ql;
            residuals[i] = res;
            weightedRes[i] = w * res;
            drTerms[i] = qt + weightedRes[i];
            ipsTerms[i] = w * r;
            sumW += w;
            sumW2 += w * w;
        }
        double totalVar = n > 1 ? DescriptiveStats.sampleVariance(drTerms) : 0.0;
        double resVar = n > 1 ? DescriptiveStats.sampleVariance(residuals) : 0.0;
        double wResVar = n > 1 ? DescriptiveStats.sampleVariance(weightedRes) : 0.0;
        double dmVar = n > 1 ? DescriptiveStats.sampleVariance(qTarget) : 0.0;
        double ipsVar = n > 1 ? DescriptiveStats.sampleVariance(ipsTerms) : 0.0;
        double vrr = ipsVar > 1e-18 ? 1.0 - (totalVar / ipsVar) : 0.0;
        double inflation = sumW > 1e-18 ? (n * sumW2) / (sumW * sumW) : 1.0;
        return new DecompositionReport(totalVar, resVar, wResVar, dmVar, vrr, inflation);
    }

    /**
     * Computes finite-sample bias-variance MSE estimate given a reference truth value.
     */
    public static double[] biasVarianceMse(double[] estimates, double truth) {
        MathGuards.requireNonEmpty(estimates, "estimates");
        MathGuards.requireFinite(truth, "truth");
        double mean = DescriptiveStats.mean(estimates);
        double bias = mean - truth;
        double var = estimates.length > 1 ? DescriptiveStats.sampleVariance(estimates) : 0.0;
        double mse = bias * bias + var;
        return new double[]{bias, var, mse};
    }
}
