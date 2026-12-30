package com.grindbandit;

import com.grindbandit.calibration.bins.AdaptiveReliabilityBins;
import com.grindbandit.data.sketch.BloomFilter;
import com.grindbandit.data.sketch.CountMinSketch;
import com.grindbandit.data.sketch.HyperLogLog;
import com.grindbandit.linalg.ext.CholeskyDecomposition;
import com.grindbandit.linalg.ext.JacobiEigen;
import com.grindbandit.ope.estimators.MarginalizedIps;
import com.grindbandit.policies.wrappers.EpsilonFloorWrapper;
import com.grindbandit.policies.wrappers.SoftmaxTuner;
import com.grindbandit.sim.synthetic.LogDatasetGenerator;
import com.grindbandit.stats.hypothesis.AnovaOneWay;
import com.grindbandit.stats.hypothesis.ChiSquaredTest;
import java.util.Random;

/**
 * Property-based and randomized stress tests verifying mathematical invariants
 * across policies, calibration, linear algebra, sketches, and hypothesis tests.
 */
public final class StressPropertyTest {

    private StressPropertyTest() {}

    public static void runAll() {
        testSimplexAndFloorInvariants();
        testSoftmaxShiftInvariance();
        testCholeskyIdentityStress();
        testEigenSymmetryStress();
        testOpeSelfNormalizedBounds();
        testHypothesisPValueBounds();
        testSketchMonotonicity();
        testAdaptiveBinsPartition();
    }

    private static void testSimplexAndFloorInvariants() {
        Random rng = new Random(1001L);
        EpsilonFloorWrapper floor = new EpsilonFloorWrapper(0.05);
        for (int trial = 0; trial < 50; trial++) {
            int k = 2 + rng.nextInt(8);
            double[] raw = new double[k];
            for (int i = 0; i < k; i++) raw[i] = rng.nextDouble() * 10.0;
            double[] out = floor.apply(raw);
            double sum = 0.0;
            for (double p : out) {
                TestAssert.assertTrue(p >= 0.05 - 1e-12, "Floor holds on trial " + trial);
                TestAssert.assertTrue(p <= 1.0 + 1e-12, "Upper bound holds");
                sum += p;
            }
            TestAssert.assertNear(1.0, sum, 1e-11, "Simplex sums to 1");
        }
    }

    private static void testSoftmaxShiftInvariance() {
        Random rng = new Random(2002L);
        for (int trial = 0; trial < 25; trial++) {
            double[] scores = new double[5];
            double[] shifted = new double[5];
            double offset = (rng.nextDouble() - 0.5) * 1000.0;
            for (int i = 0; i < 5; i++) {
                scores[i] = rng.nextGaussian() * 3.0;
                shifted[i] = scores[i] + offset;
            }
            double[] p1 = SoftmaxTuner.softmax(scores, 1.5);
            double[] p2 = SoftmaxTuner.softmax(shifted, 1.5);
            for (int i = 0; i < 5; i++) {
                TestAssert.assertNear(p1[i], p2[i], 1e-11, "Softmax shift invariance");
            }
        }
    }

    private static void testCholeskyIdentityStress() {
        Random rng = new Random(3003L);
        for (int trial = 0; trial < 15; trial++) {
            int d = 2 + rng.nextInt(5);
            double[][] m = new double[d][d];
            for (int i = 0; i < d; i++) {
                for (int j = 0; j < d; j++) m[i][j] = rng.nextGaussian();
            }
            double[][] spd = new double[d][d];
            for (int r = 0; r < d; r++) {
                for (int c = 0; c < d; c++) {
                    double s = (r == c) ? 1.0 : 0.0;
                    for (int k = 0; k < d; k++) s += m[k][r] * m[k][c];
                    spd[r][c] = s;
                }
            }
            CholeskyDecomposition chol = new CholeskyDecomposition(spd);
            double[] b = new double[d];
            for (int i = 0; i < d; i++) b[i] = rng.nextGaussian();
            double[] x = chol.solve(b);
            for (int r = 0; r < d; r++) {
                double ax = 0.0;
                for (int c = 0; c < d; c++) ax += spd[r][c] * x[c];
                TestAssert.assertNear(b[r], ax, 1e-8, "Cholesky Ax=b");
            }
        }
    }

    private static void testEigenSymmetryStress() {
        Random rng = new Random(4004L);
        int d = 4;
        double[][] sym = new double[d][d];
        for (int r = 0; r < d; r++) {
            for (int c = r; c < d; c++) {
                double v = rng.nextGaussian();
                sym[r][c] = v;
                sym[c][r] = v;
            }
        }
        JacobiEigen.Result res = JacobiEigen.decompose(sym, 1e-12, 100);
        double traceMat = 0.0;
        double traceEig = 0.0;
        for (int i = 0; i < d; i++) {
            traceMat += sym[i][i];
            traceEig += res.eigenvalues[i];
        }
        TestAssert.assertNear(traceMat, traceEig, 1e-8, "Trace equals sum of eigenvalues");
    }

    private static void testOpeSelfNormalizedBounds() {
        LogDatasetGenerator.Dataset ds = LogDatasetGenerator.generate(250, 4, 3, 0.4, 0.1, 5005L);
        MarginalizedIps.Result res = MarginalizedIps.estimate(
                ds.actions, ds.rewards, ds.behaviorProbs, ds.targetProbs, 20.0);
        TestAssert.assertInRange(res.selfNormalized, 0.0, 1.0, "SNIPS bounded in [0,1] for binary rewards");
        TestAssert.assertInRange(res.effectiveSampleSize, 1.0, 250.0, "ESS bounded in [1, n]");
    }

    private static void testHypothesisPValueBounds() {
        Random rng = new Random(6006L);
        for (int t = 0; t < 10; t++) {
            double[][] groups = new double[3][12];
            for (int g = 0; g < 3; g++) {
                for (int i = 0; i < 12; i++) groups[g][i] = rng.nextGaussian() + g * 0.3;
            }
            AnovaOneWay.Result r = AnovaOneWay.test(groups);
            TestAssert.assertInRange(r.pValue, 0.0, 1.0, "ANOVA p in [0,1]");
            TestAssert.assertInRange(r.etaSquared, 0.0, 1.0, "Eta squared in [0,1]");
            double p = ChiSquaredTest.upperTailChiSquared(Math.abs(rng.nextGaussian() * 5.0), 1 + rng.nextInt(6));
            TestAssert.assertInRange(p, 0.0, 1.0, "Chi-squared p in [0,1]");
        }
    }

    private static void testSketchMonotonicity() {
        CountMinSketch cms = new CountMinSketch(4, 128);
        BloomFilter bf = new BloomFilter(300, 0.02);
        HyperLogLog hll = new HyperLogLog(8);
        long prev = 0;
        for (int i = 0; i < 100; i++) {
            String key = "k-" + i;
            cms.add(key, 1);
            bf.add(key);
            hll.add(key);
            long cur = hll.estimate();
            TestAssert.assertTrue(cur >= 0, "HLL non-negative");
            TestAssert.assertTrue(bf.mightContain(key), "Bloom contains inserted");
            TestAssert.assertTrue(cms.estimate(key) >= 1, "CMS >= 1");
            prev = cur;
        }
        TestAssert.assertTrue(prev > 40, "HLL grew meaningfully: " + prev);
    }

    private static void testAdaptiveBinsPartition() {
        Random rng = new Random(7007L);
        int n = 100;
        double[] probs = new double[n];
        double[] labels = new double[n];
        for (int i = 0; i < n; i++) {
            probs[i] = rng.nextDouble();
            labels[i] = rng.nextDouble() < probs[i] ? 1.0 : 0.0;
        }
        AdaptiveReliabilityBins.Summary sum = AdaptiveReliabilityBins.compute(probs, labels, 5);
        int totalCount = 0;
        for (AdaptiveReliabilityBins.Bin b : sum.bins) totalCount += b.count;
        TestAssert.assertEquals(n, totalCount, "Bins partition all samples");
        TestAssert.assertInRange(sum.adaptiveEce, 0.0, 1.0, "ACE bounded");
    }
}
