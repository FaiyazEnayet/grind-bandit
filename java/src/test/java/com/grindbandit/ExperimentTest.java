package com.grindbandit;

import com.grindbandit.experiment.BanditExperimentRunner;
import com.grindbandit.experiment.CupedEstimator;
import com.grindbandit.experiment.InterleavingEvaluator;
import com.grindbandit.experiment.SampleRatioMismatch;
import com.grindbandit.experiment.VarianceReductionSuite;

import java.util.List;
import java.util.Random;

/**
 * Unit tests for com.grindbandit.experiment utilities.
 */
public final class ExperimentTest {

    public static void runAll() {
        testCupedEstimator();
        testSampleRatioMismatch();
        testInterleaving();
        testVarianceReduction();
        testBanditExperimentRunner();
    }

    private static void testCupedEstimator() {
        int n = 100;
        double[] x = new double[n];
        double[] y = new double[n];
        Random rng = new Random(42L);
        for (int i = 0; i < n; i++) {
            x[i] = rng.nextGaussian() * 5.0;
            y[i] = 2.0 + 0.9 * x[i] + rng.nextGaussian() * 0.5;
        }
        CupedEstimator.CupedResult res = CupedEstimator.adjust(y, x);
        TestAssert.assertNear(res.rawMean, res.adjustedMean, 1e-12, "CUPED preserves mean");
        TestAssert.assertTrue(res.varianceReductionRatio > 0.85, "Strong variance reduction");

        double[] yT = new double[n];
        for (int i = 0; i < n; i++) yT[i] = y[i] + 1.5;
        CupedEstimator.AbCupedResult ab = CupedEstimator.compareGroups(y, x, yT, x);
        TestAssert.assertNear(1.5, ab.adjustedLift, 1e-9, "Unbiased lift estimate");
        TestAssert.assertTrue(ab.adjustedStdError < ab.rawStdError, "Lower SE after CUPED");
    }

    private static void testSampleRatioMismatch() {
        SampleRatioMismatch.SrmResult balanced = SampleRatioMismatch.testEqualSplit(5010, 4990, 0.001);
        TestAssert.assertFalse(balanced.mismatchDetected, "Balanced split passes SRM");
        SampleRatioMismatch.SrmResult skewed = SampleRatioMismatch.testEqualSplit(5500, 4500, 0.001);
        TestAssert.assertTrue(skewed.mismatchDetected, "Skewed split triggers SRM");
    }

    private static void testInterleaving() {
        int[] a = {1, 2, 3, 4};
        int[] b = {3, 4, 5, 6};
        InterleavingEvaluator.InterleavedList il =
                InterleavingEvaluator.teamDraft(a, b, 4, new Random(9L));
        TestAssert.assertEquals(4, il.items.length, "Interleaved length");
        InterleavingEvaluator.InterleavingSummary sum =
                InterleavingEvaluator.scoreClicks(List.of(il), List.of(new int[]{0}));
        TestAssert.assertEquals(1, sum.winsA + sum.winsB, "Single click produces decisive win");
    }

    private static void testVarianceReduction() {
        int n = 50;
        double[] z = new double[n];
        double[] y = new double[n];
        Random rng = new Random(13L);
        for (int i = 0; i < n; i++) {
            z[i] = rng.nextGaussian();
            y[i] = 1.0 + 2.0 * z[i] + 0.1 * rng.nextGaussian();
        }
        VarianceReductionSuite.ControlVariateResult cv =
                VarianceReductionSuite.controlVariate(y, z, 0.0);
        TestAssert.assertTrue(cv.reductionFactor() > 10.0, "Control variate sharply reduces variance");
        double strat = VarianceReductionSuite.stratifiedMean(
                new double[][]{{1.0, 1.0}, {3.0, 3.0}}, new double[]{0.25, 0.75});
        TestAssert.assertNear(2.5, strat, 1e-12, "Stratified weighted mean");
    }

    private static void testBanditExperimentRunner() {
        double[] means = {0.2, 0.8};
        BanditExperimentRunner.PolicyFactory fixedBest = (k, seed) ->
                new BanditExperimentRunner.ArmPolicy() {
                    @Override public int selectArm(int step, Random rng) { return 1; }
                    @Override public void update(int arm, double reward) {}
                    @Override public String name() { return "oracle"; }
                };
        BanditExperimentRunner.RunSummary summary =
                BanditExperimentRunner.runBernoulli(means, fixedBest, 50, 4, 1L);
        TestAssert.assertNear(0.0, summary.meanFinalRegret, 1e-12, "Oracle has zero regret");
    }
}
