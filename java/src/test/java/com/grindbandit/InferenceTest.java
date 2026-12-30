package com.grindbandit;

import com.grindbandit.inference.AnytimeValidInference;
import com.grindbandit.inference.ConformalPrediction;
import com.grindbandit.inference.DifferenceInDifferences;
import com.grindbandit.inference.DoublyRobustAte;
import com.grindbandit.inference.InverseProbabilityWeighting;

/**
 * Tests for causal inference and anytime-valid sequential inference modules.
 */
public final class InferenceTest {

    private InferenceTest() {
    }

    public static void runAll() {
        testAnytimeValid();
        testConformal();
        testIpwAndAipw();
        testDid();
    }

    private static void testAnytimeValid() {
        double[] rewards = new double[80];
        for (int i = 0; i < rewards.length; i++) {
            rewards[i] = i % 5 == 0 ? 0.0 : 1.0; // mean 0.8
        }
        AnytimeValidInference.ConfidenceInterval[] cs =
                AnytimeValidInference.empiricalBernsteinSequence(rewards, 0.05);
        TestAssert.assertEquals(80, cs.length, "cs length");
        AnytimeValidInference.ConfidenceInterval last = cs[79];
        TestAssert.assertInRange(0.8, last.lower(), last.upper(), "CS covers true mean 0.8");
        TestAssert.assertTrue(last.radius() < cs[0].radius() + 1e-12, "CS shrinks over time");

        double[] eProc = AnytimeValidInference.bettingEProcess(rewards, 0.5);
        double[] pVals = AnytimeValidInference.anytimePValues(eProc);
        TestAssert.assertTrue(eProc[79] > 5.0, "e-process grows under H1");
        TestAssert.assertTrue(pVals[79] < 0.2, "anytime p-value drops");
    }

    private static void testConformal() {
        double[] calTrue = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
        double[] calPred = {1.1, 1.9, 3.2, 3.8, 5.1, 5.9, 7.2, 7.8, 9.1, 9.9};
        ConformalPrediction cp = new ConformalPrediction().calibrate(calTrue, calPred, 0.2);
        ConformalPrediction.Interval iv = cp.predict(5.0);
        TestAssert.assertTrue(iv.width() > 0.0, "non-zero interval width");
        ConformalPrediction.CoverageReport rep = ConformalPrediction.evaluateCoverage(
                calTrue, cp.predictAll(calPred), 0.8);
        TestAssert.assertTrue(rep.empiricalCoverage() >= 0.8, "coverage >= target");
    }

    private static void testIpwAndAipw() {
        int n = 40;
        double[] t = new double[n];
        double[] y = new double[n];
        double[] e = new double[n];
        double[] mu1 = new double[n];
        double[] mu0 = new double[n];
        for (int i = 0; i < n; i++) {
            t[i] = i % 2 == 0 ? 1.0 : 0.0;
            e[i] = 0.5;
            mu0[i] = 1.0;
            mu1[i] = 3.0;
            y[i] = t[i] == 1.0 ? 3.0 : 1.0;
        }
        InverseProbabilityWeighting.AteEstimate hajek = InverseProbabilityWeighting.hajek(t, y, e, 0.05);
        InverseProbabilityWeighting.AteEstimate ht = InverseProbabilityWeighting.horvitzThompson(t, y, e, 0.05);
        InverseProbabilityWeighting.AteEstimate dr = DoublyRobustAte.estimateAipw(t, y, e, mu1, mu0, 0.05);
        TestAssert.assertNear(2.0, hajek.ate(), 1e-12, "hajek ATE=2");
        TestAssert.assertNear(2.0, ht.ate(), 1e-12, "HT ATE=2");
        TestAssert.assertNear(2.0, dr.ate(), 1e-12, "AIPW ATE=2");
    }

    private static void testDid() {
        DifferenceInDifferences.DidResult res = DifferenceInDifferences.estimate(
                new double[]{10, 10, 10, 10},
                new double[]{12, 12, 12, 12},
                new double[]{20, 20, 20, 20},
                new double[]{27, 27, 27, 27});
        TestAssert.assertNear(5.0, res.estimate(), 1e-12, "DiD = (27-20)-(12-10) = 5");
    }
}
