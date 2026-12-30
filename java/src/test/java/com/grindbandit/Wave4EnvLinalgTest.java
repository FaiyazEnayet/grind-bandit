package com.grindbandit;

import com.grindbandit.linalg.ext.CholeskyDecomposition;
import com.grindbandit.linalg.ext.JacobiEigen;
import com.grindbandit.linalg.ext.LowRankSvd;
import com.grindbandit.linalg.ext.PowerIteration;
import com.grindbandit.sim.environments.ContextualGridEnv;
import com.grindbandit.sim.environments.DelayedConversionEnv;
import com.grindbandit.sim.environments.HierarchicalSkillEnv;
import com.grindbandit.sim.environments.NonStationaryAbEnv;
import java.util.List;

/**
 * Unit tests for Wave 4 simulation environments and extended linear algebra decompositions.
 */
public final class Wave4EnvLinalgTest {

    private Wave4EnvLinalgTest() {}

    public static void runAll() {
        testContextualGridEnv();
        testDelayedConversionEnv();
        testNonStationaryAbEnv();
        testHierarchicalSkillEnv();
        testCholesky();
        testJacobiEigen();
        testPowerIteration();
        testLowRankSvd();
    }

    private static void testContextualGridEnv() {
        ContextualGridEnv env = new ContextualGridEnv(4, 3, 42L);
        double[] x = env.sampleContext();
        TestAssert.assertEquals(3, x.length, "Context dim = 3");
        int opt = env.optimalAction(x);
        double optP = env.optimalRewardProbability(x);
        for (int a = 0; a < env.numActions(); a++) {
            double p = env.rewardProbability(x, a);
            TestAssert.assertInRange(p, 0.0, 1.0, "Prob bounded [0,1]");
            TestAssert.assertTrue(optP >= p - 1e-12, "Optimal arm maximizes probability");
        }
        TestAssert.assertTrue(opt >= 0 && opt < 4, "Valid optimal action index");
    }

    private static void testDelayedConversionEnv() {
        DelayedConversionEnv env = new DelayedConversionEnv(new double[]{0.2, 0.8}, 0.5, 11L);
        int totalArrived = 0;
        for (int t = 0; t < 40; t++) {
            List<DelayedConversionEnv.ConversionEvent> evs = env.step(t % 2);
            totalArrived += evs.size();
        }
        TestAssert.assertEquals(40, env.currentStep(), "40 steps executed");
        TestAssert.assertEquals(40, totalArrived + env.pendingCount(), "All events accounted for");
    }

    private static void testNonStationaryAbEnv() {
        NonStationaryAbEnv abrupt = new NonStationaryAbEnv(
                new double[]{0.8, 0.2}, new double[]{0.1, 0.9}, 50, NonStationaryAbEnv.Regime.ABRUPT, 5L);
        TestAssert.assertNear(0.8, abrupt.meanAt(0, 10), 1e-12, "Pre-shift arm 0");
        TestAssert.assertNear(0.9, abrupt.meanAt(1, 60), 1e-12, "Post-shift arm 1");
        TestAssert.assertNear(0.9, abrupt.bestMeanAt(60), 1e-12, "Best mean post-shift");

        NonStationaryAbEnv sine = new NonStationaryAbEnv(
                new double[]{0.2, 0.3}, new double[]{0.8, 0.7}, 20, NonStationaryAbEnv.Regime.SINUSOIDAL, 5L);
        double r = sine.pull(0);
        TestAssert.assertTrue(r == 0.0 || r == 1.0, "Binary reward emitted");
    }

    private static void testHierarchicalSkillEnv() {
        HierarchicalSkillEnv env = new HierarchicalSkillEnv(3, new int[]{-1, 0, 1}, 0.2, 9L);
        double before = env.averageMastery();
        for (int i = 0; i < 30; i++) env.practice(i % 3);
        double after = env.averageMastery();
        TestAssert.assertTrue(after > before, "Mastery improves with practice");
        TestAssert.assertEquals(3, env.masterySnapshot().length, "Snapshot length 3");
    }

    private static void testCholesky() {
        double[][] a = {
                {4.0, 12.0, -16.0},
                {12.0, 37.0, -43.0},
                {-16.0, -43.0, 98.0}
        };
        CholeskyDecomposition chol = new CholeskyDecomposition(a);
        double[] b = {1.0, 2.0, 3.0};
        double[] x = chol.solve(b);
        for (int r = 0; r < 3; r++) {
            double ax = 0.0;
            for (int c = 0; c < 3; c++) ax += a[r][c] * x[c];
            TestAssert.assertNear(b[r], ax, 1e-9, "Cholesky solve residual row " + r);
        }
        double[][] inv = chol.inverse();
        for (int r = 0; r < 3; r++) {
            double diag = 0.0;
            for (int c = 0; c < 3; c++) diag += a[r][c] * inv[c][r];
            TestAssert.assertNear(1.0, diag, 1e-9, "A * A^-1 diagonal = 1");
        }
        TestAssert.assertNear(Math.log(36.0), chol.logDeterminant(), 1e-9, "Log determinant exact");
    }

    private static void testJacobiEigen() {
        double[][] s = {{3.0, 1.0}, {1.0, 3.0}};
        JacobiEigen.Result res = JacobiEigen.decompose(s, 1e-12, 50);
        TestAssert.assertNear(4.0, res.eigenvalues[0], 1e-10, "Top eigenvalue = 4");
        TestAssert.assertNear(2.0, res.eigenvalues[1], 1e-10, "Second eigenvalue = 2");
        double dot = res.eigenvectors[0][0] * res.eigenvectors[0][1]
                + res.eigenvectors[1][0] * res.eigenvectors[1][1];
        TestAssert.assertNear(0.0, dot, 1e-10, "Eigenvectors orthogonal");
    }

    private static void testPowerIteration() {
        double[][] m = {{5.0, 2.0}, {2.0, 2.0}};
        PowerIteration.EigenPair ep = PowerIteration.dominant(m, 200, 1e-12, 13L);
        TestAssert.assertNear(6.0, ep.eigenvalue, 1e-8, "Dominant eigenvalue = 6");
    }

    private static void testLowRankSvd() {
        double[][] m = {{3.0, 2.0, 2.0}, {2.0, 3.0, -2.0}};
        LowRankSvd.Factors f = LowRankSvd.compute(m, 2);
        TestAssert.assertNear(5.0, f.singularValues[0], 1e-9, "First singular value = 5");
        TestAssert.assertNear(3.0, f.singularValues[1], 1e-9, "Second singular value = 3");
        double[][] recon = LowRankSvd.reconstruct(f);
        for (int i = 0; i < m.length; i++) {
            for (int j = 0; j < m[0].length; j++) {
                TestAssert.assertNear(m[i][j], recon[i][j], 1e-8, "Exact SVD reconstruction");
            }
        }
    }
}
