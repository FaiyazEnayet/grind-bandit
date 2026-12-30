package com.grindbandit;

import com.grindbandit.concurrent.BoundedRingBuffer;
import com.grindbandit.concurrent.SlidingWindowRateLimiter;
import com.grindbandit.encoding.CategoricalEncoders;
import com.grindbandit.geometry.DistanceMetrics;
import com.grindbandit.information.DistributionDivergence;
import com.grindbandit.information.MutualInformationEstimator;
import com.grindbandit.robust.RansacLineFitter;
import com.grindbandit.robust.RobustLocationScale;
import com.grindbandit.robust.TheilSenRegressor;
import com.grindbandit.sampling.QuasiRandomSequences;
import com.grindbandit.signal.CorrelationAnalysis;
import com.grindbandit.signal.SignalFilters;
import com.grindbandit.survival.KaplanMeierEstimator;
import com.grindbandit.survival.LogRankTest;
import com.grindbandit.survival.NelsonAalenEstimator;
import com.grindbandit.validation.DatasetContractValidator;

import java.util.List;
import java.util.Map;

/**
 * Unit tests for survival, robust statistics, signal processing, information
 * theory, quasi-random sampling, geometry, encoding, validation, and concurrency.
 */
public final class UtilityPackagesTest {

    public static void runAll() {
        testSurvival();
        testRobust();
        testSignal();
        testInformation();
        testSamplingAndGeometry();
        testEncodingValidationConcurrent();
    }

    private static void testSurvival() {
        double[] d = {1.0, 2.0, 3.0, 4.0, 5.0};
        boolean[] ev = {true, false, true, true, false};
        KaplanMeierEstimator.SurvivalCurve km = KaplanMeierEstimator.fit(d, ev);
        TestAssert.assertTrue(km.survivalAt(0.0) == 1.0, "Survival at t=0 is 1");
        TestAssert.assertTrue(km.survivalAt(4.0) < 1.0, "Survival decays after events");
        TestAssert.assertTrue(km.restrictedMeanSurvivalTime(4.0) > 0.0, "Positive RMST");

        List<NelsonAalenEstimator.HazardPoint> na = NelsonAalenEstimator.fit(d, ev);
        TestAssert.assertEquals(3, na.size(), "Three event timestamps");
        TestAssert.assertInRange(NelsonAalenEstimator.survivalFromHazard(na.get(2).cumulativeHazard),
                0.0, 1.0, "Valid hazard survival");

        LogRankTest.TestResult lr = LogRankTest.compare(
                new double[]{1.0, 2.0, 2.5}, new boolean[]{true, true, true},
                new double[]{8.0, 9.0, 10.0}, new boolean[]{true, true, true});
        TestAssert.assertTrue(lr.chiSquared > 0.0, "Log-rank detects group separation");
    }

    private static void testRobust() {
        double[] vals = {1.0, 2.0, 3.0, 4.0, 100.0};
        TestAssert.assertNear(3.0, RobustLocationScale.median(vals), 1e-12, "Median resists outlier");
        TestAssert.assertNear(3.0, RobustLocationScale.trimmedMean(vals, 0.2), 1e-12, "Trimmed mean");
        TestAssert.assertTrue(RobustLocationScale.huberLocation(vals, 1.35, 50, 1e-6) < 10.0,
                "Huber resists outlier");

        double[] x = {0.0, 1.0, 2.0, 3.0, 4.0};
        double[] y = {1.0, 3.0, 5.0, 7.0, 50.0};
        TheilSenRegressor.FitResult ts = TheilSenRegressor.fit(x, y);
        TestAssert.assertNear(2.0, ts.slope, 1e-9, "Theil-Sen recovers slope 2");

        RansacLineFitter.RansacResult rr = RansacLineFitter.fit(x, y, 0.5, 40, 7L);
        TestAssert.assertTrue(rr.inlierCount >= 4, "RANSAC identifies 4 inliers");
    }

    private static void testSignal() {
        double[] sig = {1.0, 2.0, 1.0, 2.0, 1.0, 2.0};
        TestAssert.assertEquals(6, SignalFilters.simpleMovingAverage(sig, 2).length, "SMA length");
        TestAssert.assertEquals(6, SignalFilters.ewma(sig, 0.5).length, "EWMA length");
        double[] spiked = {1.0, 1.0, 100.0, 1.0, 1.0};
        double[] clean = SignalFilters.hampelFilter(spiked, 2, 3.0);
        TestAssert.assertNear(1.0, clean[2], 1e-9, "Hampel replaces spike");
        double[] acf = CorrelationAnalysis.autocorrelation(sig, 2);
        TestAssert.assertNear(1.0, acf[0], 1e-12, "Lag-0 ACF = 1");
        int[] peaks = CorrelationAnalysis.findLocalPeaks(new double[]{0.0, 5.0, 0.0, 4.0, 0.0}, 1.0);
        TestAssert.assertEquals(2, peaks.length, "Two local peaks");
    }

    private static void testInformation() {
        double[] p = {0.5, 0.5};
        double[] q = {0.8, 0.2};
        TestAssert.assertNear(Math.log(2.0), DistributionDivergence.shannonEntropy(p), 1e-12, "Uniform entropy");
        TestAssert.assertNear(0.0, DistributionDivergence.klDivergence(p, p), 1e-12, "Self KL = 0");
        TestAssert.assertTrue(DistributionDivergence.jensenShannonDivergence(p, q) > 0.0, "Positive JS");
        TestAssert.assertNear(0.0, DistributionDivergence.hellingerDistance(p, p), 1e-12, "Self Hellinger = 0");
        TestAssert.assertNear(0.3, DistributionDivergence.wasserstein1D(p, q), 1e-12, "Wasserstein 1D");
        double nmi = MutualInformationEstimator.normalizedMutualInformation(
                new int[]{0, 0, 1, 1}, new int[]{0, 0, 1, 1}, 2, 2);
        TestAssert.assertNear(1.0, nmi, 1e-12, "Perfect NMI = 1");
    }

    private static void testSamplingAndGeometry() {
        double[][] halton = QuasiRandomSequences.halton(10, 3);
        TestAssert.assertEquals(10, halton.length, "Halton rows");
        double[][] lhs = QuasiRandomSequences.latinHypercube(10, 2, 42L);
        TestAssert.assertEquals(10, lhs.length, "LHS rows");
        TestAssert.assertNear(5.0, DistanceMetrics.euclidean(new double[]{0, 0}, new double[]{3, 4}), 1e-12, "3-4-5");
        TestAssert.assertNear(1.0, DistanceMetrics.cosineSimilarity(new double[]{1, 2}, new double[]{2, 4}), 1e-12, "Cosine");
        TestAssert.assertNear(0.5, DistanceMetrics.jaccardDistance(
                new boolean[]{true, true, false}, new boolean[]{true, false, false}), 1e-12, "Jaccard distance");
    }

    private static void testEncodingValidationConcurrent() {
        Map<String, Double> freq = CategoricalEncoders.fitFrequencyEncoder(new String[]{"a", "a", "b"});
        TestAssert.assertNear(2.0 / 3.0, freq.get("a"), 1e-12, "Frequency encoding");
        Map<String, Double> targ = CategoricalEncoders.fitTargetEncoder(
                new String[]{"a", "a", "b"}, new double[]{1.0, 1.0, 0.0}, 1.0);
        TestAssert.assertTrue(targ.get("a") > targ.get("b"), "Target encoding ordering");
        TestAssert.assertEquals(8, CategoricalEncoders.hashFeatures(new String[]{"x", "y"}, 8).length, "Hash dim");

        DatasetContractValidator.ValidationResult vr = DatasetContractValidator.validateBanditLog(
                new int[]{0, 1}, new double[]{1.0, 0.0}, new double[]{0.5, 0.5}, 2, 0.1);
        TestAssert.assertTrue(vr.valid, "Valid bandit log");

        BoundedRingBuffer<Integer> ring = new BoundedRingBuffer<>(3);
        ring.add(1);
        ring.add(2);
        ring.add(3);
        ring.add(4);
        TestAssert.assertEquals(List.of(2, 3, 4), ring.snapshot(), "Ring buffer evicts oldest");

        SlidingWindowRateLimiter rl = new SlidingWindowRateLimiter(2, 1000L);
        TestAssert.assertTrue(rl.tryAcquire(100L), "Acquire 1");
        TestAssert.assertTrue(rl.tryAcquire(200L), "Acquire 2");
        TestAssert.assertFalse(rl.tryAcquire(300L), "Rate limited");
        TestAssert.assertTrue(rl.tryAcquire(1200L), "Allowed after window slide");
    }
}
