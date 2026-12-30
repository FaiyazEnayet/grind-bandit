package com.grindbandit.inference;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;

/**
 * Augmented Inverse Probability Weighting (AIPW / Doubly Robust) estimator for
 * Average Treatment Effect (ATE) with influence-function standard errors.
 */
public final class DoublyRobustAte {

    private DoublyRobustAte() {
    }

    public static InverseProbabilityWeighting.AteEstimate estimateAipw(
            double[] treatment,
            double[] outcome,
            double[] propensity,
            double[] mu1Hat,
            double[] mu0Hat,
            double clipMin) {
        MathGuards.requireSameLength(treatment, outcome, "treatment", "outcome");
        MathGuards.requireSameLength(treatment, propensity, "treatment", "propensity");
        MathGuards.requireSameLength(treatment, mu1Hat, "treatment", "mu1Hat");
        MathGuards.requireSameLength(treatment, mu0Hat, "treatment", "mu0Hat");
        MathGuards.requireOpenInterval(clipMin, 0.0, 0.5, "clipMin");
        int n = outcome.length;
        double[] psi = new double[n];
        double[] w1 = new double[n];
        double[] w0 = new double[n];

        for (int i = 0; i < n; i++) {
            double t = MathGuards.requireBinaryOutcome(treatment[i], "treatment[" + i + "]");
            double y = MathGuards.requireFinite(outcome[i], "outcome[" + i + "]");
            double e = MathGuards.clamp(propensity[i], clipMin, 1.0 - clipMin);
            double m1 = MathGuards.requireFinite(mu1Hat[i], "mu1Hat[" + i + "]");
            double m0 = MathGuards.requireFinite(mu0Hat[i], "mu0Hat[" + i + "]");
            if (t == 1.0) {
                w1[i] = 1.0 / e;
                psi[i] = (m1 - m0) + w1[i] * (y - m1);
            } else {
                w0[i] = 1.0 / (1.0 - e);
                psi[i] = (m1 - m0) - w0[i] * (y - m0);
            }
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(psi);
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        double[] ci = DescriptiveStats.normalCi95(stats.mean(), se);
        return new InverseProbabilityWeighting.AteEstimate(
                "aipw_dr",
                stats.mean(),
                se,
                ci[0],
                ci[1],
                DescriptiveStats.kishEss(w1),
                DescriptiveStats.kishEss(w0));
    }
}
