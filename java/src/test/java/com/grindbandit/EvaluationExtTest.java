package com.grindbandit;

import com.grindbandit.evaluation.ext.ConfidenceIntervalSuite;
import com.grindbandit.evaluation.ext.CrossPolicyCorrelation;
import com.grindbandit.evaluation.ext.PolicyDominanceTest;
import com.grindbandit.evaluation.ext.RegretCurveAnalyzer;
import com.grindbandit.evaluation.ext.RewardDistributionSummary;

/**
 * Unit tests for extended evaluation metrics, regret analysis, and confidence intervals.
 */
public final class EvaluationExtTest {

    private EvaluationExtTest() {}

    public static void runAll() {
        testRegretCurve();
        testConfidenceIntervals();
        testPolicyDominance();
        testCrossPolicyCorrelation();
        testRewardSummary();
    }

    private static void testRegretCurve() {
        double[] opt = {1, 1, 1, 1, 1, 1, 1, 1};
        double[] act = {0.2, 0.5, 0.8, 0.9, 0.95, 1.0, 1.0, 1.0};
        RegretCurveAnalyzer.Summary s = RegretCurveAnalyzer.analyze(opt, act);
        TestAssert.assertNear(1.65, s.totalRegret, 1e-12, "Total regret exact");
        TestAssert.assertNear(0.8, s.peakInstantRegret, 1e-12, "Peak instant regret exact");
        TestAssert.assertEquals(8, s.cumulative.length, "Cumulative curve length 8");
    }

    private static void testConfidenceIntervals() {
        ConfidenceIntervalSuite.Interval w = ConfidenceIntervalSuite.wilsonScore(50, 100, 0.95);
        TestAssert.assertNear(0.5, w.estimate, 1e-12, "Wilson center 0.5");
        TestAssert.assertTrue(w.contains(0.5) && w.lower > 0.39 && w.upper < 0.61, "Wilson bounds sane");

        double[] samples = {1, 2, 3, 4, 5};
        ConfidenceIntervalSuite.Interval m = ConfidenceIntervalSuite.waldMean(samples, 0.95);
        TestAssert.assertNear(3.0, m.estimate, 1e-12, "Wald mean = 3");
        TestAssert.assertTrue(m.contains(3.0), "Wald contains mean");

        ConfidenceIntervalSuite.Interval h = ConfidenceIntervalSuite.hoeffding(samples, 0.0, 5.0, 0.05);
        TestAssert.assertTrue(h.lower >= 0.0 && h.upper <= 5.0, "Hoeffding clamped to range");
    }

    private static void testPolicyDominance() {
        PolicyDominanceTest.PairwiseResult r = PolicyDominanceTest.compare(
                new double[]{1.0, 0.8, 0.6, 0.5}, new double[]{0.5, 0.7, 0.6, 0.9}, 1e-9);
        TestAssert.assertNear(0.5, r.winRateA, 1e-12, "A wins 2/4");
        TestAssert.assertNear(0.25, r.winRateB, 1e-12, "B wins 1/4");
        TestAssert.assertNear(0.25, r.tieRate, 1e-12, "Tie 1/4");
        double[][] wm = PolicyDominanceTest.winMatrix(new double[][]{{1, 2}, {0, 1}}, 1e-9);
        TestAssert.assertNear(1.0, wm[0][1], 1e-12, "Policy 0 dominates policy 1");
    }

    private static void testCrossPolicyCorrelation() {
        double[][] mat = CrossPolicyCorrelation.correlationMatrix(
                new double[][]{{1, 2, 3, 4}, {2, 4, 6, 8}, {4, 3, 2, 1}});
        TestAssert.assertNear(1.0, mat[0][1], 1e-12, "Perfect positive correlation");
        TestAssert.assertNear(-1.0, mat[0][2], 1e-12, "Perfect negative correlation");
    }

    private static void testRewardSummary() {
        RewardDistributionSummary sum = RewardDistributionSummary.summarize(new double[]{0, 1, 2, 3, 4, 0, 5, 6, 7, 8});
        TestAssert.assertEquals(10, sum.count, "Count = 10");
        TestAssert.assertNear(0.2, sum.zeroFraction, 1e-12, "Zero fraction = 0.2");
        TestAssert.assertNear(0.0, sum.min, 1e-12, "Min = 0");
        TestAssert.assertNear(8.0, sum.max, 1e-12, "Max = 8");
    }
}
