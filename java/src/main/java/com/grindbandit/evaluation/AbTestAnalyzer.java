package com.grindbandit.evaluation;

import com.grindbandit.math.MathGuards;
import com.grindbandit.stats.HypothesisTests;
import com.grindbandit.stats.ProbabilityDistributions;

/**
 * End-to-end A/B experiment analyzer combining frequentist proportion tests,
 * Sample Ratio Mismatch (SRM) checks, Wilson intervals, and Bayesian win probability.
 */
public final class AbTestAnalyzer {

    public record AbReport(
            int controlSuccesses,
            int controlTotal,
            int treatmentSuccesses,
            int treatmentTotal,
            double controlRate,
            double treatmentRate,
            double absoluteLift,
            double relativeLift,
            double[] controlCi,
            double[] treatmentCi,
            double zStatistic,
            double pValue,
            double srmPValue,
            boolean srmWarning,
            double bayesianProbTreatmentWins,
            boolean significant) {
    }

    private AbTestAnalyzer() {
    }

    public static AbReport analyze(
            int controlSuccesses,
            int controlTotal,
            int treatmentSuccesses,
            int treatmentTotal,
            double expectedTreatmentSplit,
            double alpha) {
        MathGuards.requireOpenInterval(expectedTreatmentSplit, 0.0, 1.0, "expectedTreatmentSplit");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");

        HypothesisTests.TestResult zTest = HypothesisTests.twoProportionZTest(
                treatmentSuccesses, treatmentTotal, controlSuccesses, controlTotal, alpha);
        double[] cCi = ProbabilityDistributions.wilsonScoreCi(controlSuccesses, controlTotal, alpha);
        double[] tCi = ProbabilityDistributions.wilsonScoreCi(treatmentSuccesses, treatmentTotal, alpha);
        double cRate = (double) controlSuccesses / controlTotal;
        double tRate = (double) treatmentSuccesses / treatmentTotal;
        double absLift = tRate - cRate;
        double relLift = cRate > 0.0 ? absLift / cRate : 0.0;

        int total = controlTotal + treatmentTotal;
        double expT = total * expectedTreatmentSplit;
        double expC = total * (1.0 - expectedTreatmentSplit);
        HypothesisTests.TestResult srm = HypothesisTests.chiSquaredGoodnessOfFit(
                new double[]{controlTotal, treatmentTotal},
                new double[]{expC, expT});
        double bayesWin = bayesianBetaWinProb(
                1.0 + controlSuccesses, 1.0 + (controlTotal - controlSuccesses),
                1.0 + treatmentSuccesses, 1.0 + (treatmentTotal - treatmentSuccesses));

        return new AbReport(
                controlSuccesses,
                controlTotal,
                treatmentSuccesses,
                treatmentTotal,
                cRate,
                tRate,
                absLift,
                relLift,
                cCi,
                tCi,
                zTest.statistic(),
                zTest.pValue(),
                srm.pValue(),
                srm.pValue() < 0.001,
                bayesWin,
                zTest.pValue() < alpha);
    }

    /**
     * Exact/numerical integration for P(Beta(aT, bT) > Beta(aC, bC)).
     */
    public static double bayesianBetaWinProb(double aC, double bC, double aT, double bT) {
        int grid = 400;
        double sum = 0.0;
        double step = 1.0 / grid;
        for (int i = 0; i < grid; i++) {
            double x = (i + 0.5) * step;
            double pdfT = ProbabilityDistributions.betaPdf(x, aT, bT);
            double cdfC = ProbabilityDistributions.betaCdf(x, aC, bC);
            if (Double.isFinite(pdfT) && Double.isFinite(cdfC)) {
                sum += pdfT * cdfC * step;
            }
        }
        return MathGuards.clamp(sum, 0.0, 1.0);
    }
}
