package com.grindbandit.inference;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;

/**
 * Inverse Probability Weighting (IPW) estimators for binary-treatment ATE:
 * Horvitz-Thompson, Hajek (self-normalized), and stabilized/clipped IPW.
 */
public final class InverseProbabilityWeighting {

    public record AteEstimate(
            String method,
            double ate,
            double standardError,
            double ciLower,
            double ciUpper,
            double treatedEss,
            double controlEss) {
    }

    private InverseProbabilityWeighting() {
    }

    public static AteEstimate hajek(double[] treatment, double[] outcome, double[] propensity, double clipMin) {
        MathGuards.requireSameLength(treatment, outcome, "treatment", "outcome");
        MathGuards.requireSameLength(treatment, propensity, "treatment", "propensity");
        MathGuards.requireOpenInterval(clipMin, 0.0, 0.5, "clipMin");
        int n = outcome.length;
        double[] w1 = new double[n];
        double[] w0 = new double[n];
        double sumW1 = 0.0;
        double sumW0 = 0.0;
        double sumW1Y = 0.0;
        double sumW0Y = 0.0;
        for (int i = 0; i < n; i++) {
            double t = MathGuards.requireBinaryOutcome(treatment[i], "treatment[" + i + "]");
            double y = MathGuards.requireFinite(outcome[i], "outcome[" + i + "]");
            double e = MathGuards.clamp(MathGuards.requireOpenInterval(propensity[i], 0.0, 1.0, "propensity"), clipMin, 1.0 - clipMin);
            if (t == 1.0) {
                w1[i] = 1.0 / e;
                sumW1 += w1[i];
                sumW1Y += w1[i] * y;
            } else {
                w0[i] = 1.0 / (1.0 - e);
                sumW0 += w0[i];
                sumW0Y += w0[i] * y;
            }
        }
        double mu1 = sumW1 > 0.0 ? sumW1Y / sumW1 : Double.NaN;
        double mu0 = sumW0 > 0.0 ? sumW0Y / sumW0 : Double.NaN;
        double ate = mu1 - mu0;

        double[] influence = new double[n];
        for (int i = 0; i < n; i++) {
            double y = outcome[i];
            if (treatment[i] == 1.0) {
                influence[i] = (n * w1[i] / Math.max(1e-12, sumW1)) * (y - mu1);
            } else {
                influence[i] = -(n * w0[i] / Math.max(1e-12, sumW0)) * (y - mu0);
            }
        }
        double se = n > 1 ? DescriptiveStats.sampleStdDev(influence) / Math.sqrt(n) : 0.0;
        double[] ci = DescriptiveStats.normalCi95(ate, se);
        return new AteEstimate("ipw_hajek", ate, se, ci[0], ci[1],
                sumW1 > 0.0 ? DescriptiveStats.kishEss(w1) : 0.0,
                sumW0 > 0.0 ? DescriptiveStats.kishEss(w0) : 0.0);
    }

    public static AteEstimate horvitzThompson(double[] treatment, double[] outcome, double[] propensity, double clipMin) {
        MathGuards.requireSameLength(treatment, outcome, "treatment", "outcome");
        MathGuards.requireSameLength(treatment, propensity, "treatment", "propensity");
        MathGuards.requireOpenInterval(clipMin, 0.0, 0.5, "clipMin");
        int n = outcome.length;
        double[] terms = new double[n];
        double[] w1 = new double[n];
        double[] w0 = new double[n];
        for (int i = 0; i < n; i++) {
            double t = MathGuards.requireBinaryOutcome(treatment[i], "treatment[" + i + "]");
            double y = MathGuards.requireFinite(outcome[i], "outcome[" + i + "]");
            double e = MathGuards.clamp(MathGuards.requireOpenInterval(propensity[i], 0.0, 1.0, "propensity"), clipMin, 1.0 - clipMin);
            if (t == 1.0) {
                w1[i] = 1.0 / e;
                terms[i] = w1[i] * y;
            } else {
                w0[i] = 1.0 / (1.0 - e);
                terms[i] = -w0[i] * y;
            }
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        double[] ci = DescriptiveStats.normalCi95(stats.mean(), se);
        return new AteEstimate("ipw_ht", stats.mean(), se, ci[0], ci[1],
                DescriptiveStats.kishEss(w1), DescriptiveStats.kishEss(w0));
    }
}
