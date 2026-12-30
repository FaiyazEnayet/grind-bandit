package com.grindbandit;

import com.grindbandit.math.VectorOps;
import com.grindbandit.optimization.FrankWolfeSolver;
import com.grindbandit.optimization.LineSearch;
import com.grindbandit.optimization.SimplexProjection;
import com.grindbandit.streaming.AdwinDetector;
import com.grindbandit.streaming.BloomFilter;
import com.grindbandit.streaming.CountMinSketch;
import com.grindbandit.streaming.HyperLogLog;
import com.grindbandit.streaming.TDigest;
import com.grindbandit.streaming.WelfordAccumulator;

/**
 * Tests for streaming sketches and constrained optimization utilities.
 */
public final class StreamingOptimizationTest {

    private StreamingOptimizationTest() {
    }

    public static void runAll() {
        testWelford();
        testCountMinSketch();
        testBloomFilter();
        testHyperLogLog();
        testTDigest();
        testAdwin();
        testOptimization();
    }

    private static void testWelford() {
        WelfordAccumulator a = new WelfordAccumulator();
        WelfordAccumulator b = new WelfordAccumulator();
        double[] left = {1.0, 2.0, 3.0, 4.0};
        double[] right = {5.0, 6.0, 7.0, 8.0};
        a.addAll(left);
        b.addAll(right);
        a.merge(b);
        TestAssert.assertEquals(8L, a.count(), "merged count");
        TestAssert.assertNear(4.5, a.mean(), 1e-12, "merged mean");
        TestAssert.assertNear(6.0, a.sampleVariance(), 1e-12, "merged sample var");
        TestAssert.assertNear(1.0, a.min(), 1e-12, "min");
        TestAssert.assertNear(8.0, a.max(), 1e-12, "max");
    }

    private static void testCountMinSketch() {
        CountMinSketch cms = CountMinSketch.forErrorBounds(0.01, 0.01);
        for (int i = 0; i < 50; i++) {
            cms.add("hot");
        }
        cms.add("cold", 3);
        TestAssert.assertTrue(cms.estimate("hot") >= 50, "CMS never underestimates hot");
        TestAssert.assertTrue(cms.estimate("cold") >= 3, "CMS never underestimates cold");
        TestAssert.assertEquals(53L, cms.totalCount(), "CMS total count");
    }

    private static void testBloomFilter() {
        BloomFilter bf = BloomFilter.create(500, 0.01);
        for (int i = 0; i < 200; i++) {
            bf.add("item-" + i);
        }
        for (int i = 0; i < 200; i++) {
            TestAssert.assertTrue(bf.mightContain("item-" + i), "bloom zero false negatives");
        }
        TestAssert.assertEquals(200L, bf.insertedCount(), "bloom inserted count");
    }

    private static void testHyperLogLog() {
        HyperLogLog hll = new HyperLogLog(10);
        for (int i = 0; i < 500; i++) {
            hll.add("user-" + i);
        }
        long est = hll.estimate();
        TestAssert.assertInRange(est, 400, 620, "HLL within reasonable error around 500");
    }

    private static void testTDigest() {
        TDigest td = new TDigest(100.0);
        for (int i = 1; i <= 1000; i++) {
            td.add(i);
        }
        TestAssert.assertNear(500.5, td.quantile(0.5), 25.0, "tdigest median near 500");
        TestAssert.assertNear(990.0, td.quantile(0.99), 30.0, "tdigest p99 near 990");
    }

    private static void testAdwin() {
        AdwinDetector adwin = new AdwinDetector(0.01, 200);
        for (int i = 0; i < 40; i++) {
            adwin.add(0.0);
        }
        boolean detected = false;
        for (int i = 0; i < 40; i++) {
            if (adwin.add(1.0)) {
                detected = true;
            }
        }
        TestAssert.assertTrue(detected, "adwin detects 0 -> 1 shift");
        TestAssert.assertTrue(adwin.windowMean() > 0.7, "adwin window mean reflects new regime");
    }

    private static void testOptimization() {
        double[] p = SimplexProjection.projectProbabilitySimplex(new double[]{1.2, 0.5, -0.3});
        TestAssert.assertNear(1.0, VectorOps.sum(p), 1e-12, "simplex sums to 1");
        for (double v : p) {
            TestAssert.assertTrue(v >= 0.0, "simplex non-negative");
        }
        double[] l1 = SimplexProjection.projectL1Ball(new double[]{2.0, -2.0}, 1.0);
        TestAssert.assertNear(1.0, VectorOps.norm1(l1), 1e-12, "L1 projection norm=1");
        double[] l2 = SimplexProjection.projectL2Ball(new double[]{3.0, 4.0}, 2.5);
        TestAssert.assertNear(2.5, VectorOps.norm2(l2), 1e-12, "L2 projection norm=2.5");

        double minX = LineSearch.goldenSectionMin(x -> (x - 2.3) * (x - 2.3), 0.0, 5.0, 1e-6, 100);
        TestAssert.assertNear(2.3, minX, 1e-5, "golden section finds minimum");

        FrankWolfeSolver.Solution sol = FrankWolfeSolver.minimizeOnSimplex(
                x -> 0.5 * (x[0] * x[0] + 4.0 * x[1] * x[1] + 9.0 * x[2] * x[2]),
                x -> new double[]{x[0], 4.0 * x[1], 9.0 * x[2]},
                3, 200, 1e-5);
        TestAssert.assertNear(1.0, VectorOps.sum(sol.x()), 1e-12, "FW solution on simplex");
        TestAssert.assertTrue(sol.x()[0] > sol.x()[1] && sol.x()[1] > sol.x()[2], "FW weight ordering");
    }
}
