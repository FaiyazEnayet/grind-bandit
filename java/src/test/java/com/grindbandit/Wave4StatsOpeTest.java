package com.grindbandit;

import com.grindbandit.ope.estimators.BalanceWeightedOpe;
import com.grindbandit.ope.estimators.CrossFittedDr;
import com.grindbandit.ope.estimators.DirectMethodLinear;
import com.grindbandit.ope.estimators.MarginalizedIps;
import com.grindbandit.ope.estimators.MoreRobustDoublyRobust;
import com.grindbandit.stats.hypothesis.AnovaOneWay;
import com.grindbandit.stats.hypothesis.ChiSquaredTest;
import com.grindbandit.stats.hypothesis.FisherExactTest;
import com.grindbandit.stats.hypothesis.LeveneTest;
import com.grindbandit.stats.hypothesis.NormalityDiagnostics;
import java.util.Random;

/**
 * Unit tests for Wave 4 hypothesis testing and advanced OPE estimator packages.
 */
public final class Wave4StatsOpeTest {

    private Wave4StatsOpeTest() {}

    public static void runAll() {
        testAnova();
        testChiSquared();
        testFisherExact();
        testLevene();
        testNormality();
        testDirectMethodLinear();
        testMarginalizedIps();
        testMrdr();
        testBalanceWeighted();
        testCrossFittedDr();
    }

    private static void testAnova() {
        double[][] same = {{1, 2, 3}, {1, 2, 3}, {1, 2, 3}};
        AnovaOneWay.Result r0 = AnovaOneWay.test(same);
        TestAssert.assertNear(0.0, r0.fStatistic, 1e-12, "ANOVA F=0 for identical groups");
        TestAssert.assertNear(1.0, r0.pValue, 1e-12, "ANOVA p=1 for identical groups");

        double[][] diff = {{1.0, 1.2, 0.8, 1.1}, {5.0, 5.1, 4.9, 5.2}, {9.0, 9.2, 8.8, 9.1}};
        AnovaOneWay.Result r1 = AnovaOneWay.test(diff);
        TestAssert.assertTrue(r1.fStatistic > 100.0, "ANOVA F very large for separated groups");
        TestAssert.assertTrue(r1.pValue < 1e-6, "ANOVA p tiny for separated groups");
        TestAssert.assertTrue(r1.etaSquared > 0.99, "Eta-squared near 1");

        AnovaOneWay.Result rw = AnovaOneWay.welchTest(diff);
        TestAssert.assertTrue(rw.pValue < 1e-4, "Welch ANOVA rejects separated means");
    }

    private static void testChiSquared() {
        ChiSquaredTest.Result gof = ChiSquaredTest.goodnessOfFit(
                new double[]{50, 50, 50}, new double[]{50, 50, 50});
        TestAssert.assertNear(0.0, gof.statistic, 1e-12, "GOF stat zero for exact match");
        TestAssert.assertNear(1.0, gof.pValue, 1e-12, "GOF p=1 for exact match");

        long[][] table = {{40, 10}, {10, 40}};
        ChiSquaredTest.Result ind = ChiSquaredTest.independence(table, false);
        TestAssert.assertNear(36.0, ind.statistic, 1e-9, "2x2 chi-squared = 36");
        TestAssert.assertTrue(ind.pValue < 1e-6, "2x2 chi-squared rejects independence");
        TestAssert.assertNear(0.6, ind.cramersV, 1e-9, "Cramer V = 0.6");

        ChiSquaredTest.Result yates = ChiSquaredTest.independence(table, true);
        TestAssert.assertTrue(yates.statistic < ind.statistic, "Yates correction reduces statistic");
    }

    private static void testFisherExact() {
        FisherExactTest.Result res = FisherExactTest.test(10, 0, 0, 10);
        TestAssert.assertTrue(Double.isInfinite(res.oddsRatio), "Infinite odds ratio on diagonal table");
        TestAssert.assertTrue(res.pValueTwoSided < 1e-4, "Strong significance on diagonal table");

        FisherExactTest.Result sym = FisherExactTest.test(5, 5, 5, 5);
        TestAssert.assertNear(1.0, sym.oddsRatio, 1e-12, "Unit odds ratio on uniform table");
        TestAssert.assertNear(1.0, sym.pValueTwoSided, 1e-12, "p=1 on uniform table");
    }

    private static void testLevene() {
        double[][] equalVar = {{1, 2, 3, 4}, {11, 12, 13, 14}};
        AnovaOneWay.Result r = LeveneTest.brownForsythe(equalVar);
        TestAssert.assertNear(0.0, r.fStatistic, 1e-12, "Equal variance yields F=0");

        double[][] diffVar = {{10, 10.1, 9.9, 10.0, 10.05}, {0, 20, -15, 30, -25}};
        AnovaOneWay.Result r2 = LeveneTest.test(diffVar, LeveneTest.Center.MEAN);
        TestAssert.assertTrue(r2.fStatistic > 5.0, "Levene detects variance disparity");
    }

    private static void testNormality() {
        Random rng = new Random(123L);
        double[] normal = new double[400];
        for (int i = 0; i < normal.length; i++) normal[i] = rng.nextGaussian();
        NormalityDiagnostics.Report rep = NormalityDiagnostics.analyze(normal);
        TestAssert.assertTrue(Math.abs(rep.skewness) < 0.35, "Gaussian sample low skew");
        TestAssert.assertTrue(rep.pValue > 0.05, "Gaussian sample passes JB test");
        TestAssert.assertTrue(NormalityDiagnostics.looksApproximatelyNormal(normal, 0.01), "Normal flag true");

        double[] skewed = new double[200];
        for (int i = 0; i < skewed.length; i++) skewed[i] = Math.exp(rng.nextGaussian() * 1.5);
        NormalityDiagnostics.Report repS = NormalityDiagnostics.analyze(skewed);
        TestAssert.assertTrue(repS.skewness > 1.0, "Log-normal sample strongly right-skewed");
    }

    private static void testDirectMethodLinear() {
        Random rng = new Random(7L);
        int n = 120;
        double[][] x = new double[n][2];
        int[] a = new int[n];
        double[] r = new double[n];
        for (int i = 0; i < n; i++) {
            x[i][0] = 1.0;
            x[i][1] = rng.nextGaussian();
            a[i] = i % 2;
            r[i] = a[i] == 0 ? 1.0 + 2.0 * x[i][1] : 0.5 - x[i][1];
        }
        DirectMethodLinear dm = new DirectMethodLinear(2, 2, 1e-4);
        dm.fit(x, a, r);
        TestAssert.assertNear(3.0, dm.predict(new double[]{1.0, 1.0}, 0), 1e-2, "DM recovers arm 0");
        TestAssert.assertNear(-0.5, dm.predict(new double[]{1.0, 1.0}, 1), 1e-2, "DM recovers arm 1");
        double[][] tp = new double[n][2];
        for (int i = 0; i < n; i++) { tp[i][0] = 1.0; tp[i][1] = 0.0; }
        TestAssert.assertFinite(dm.evaluate(x, tp), "DM evaluation finite");
    }

    private static void testMarginalizedIps() {
        int[] clusters = {0, 1, 0, 1};
        double[] rewards = {1.0, 0.0, 1.0, 0.0};
        double[][] pb = {{0.5, 0.5}, {0.5, 0.5}, {0.5, 0.5}, {0.5, 0.5}};
        double[][] pt = {{0.8, 0.2}, {0.8, 0.2}, {0.8, 0.2}, {0.8, 0.2}};
        MarginalizedIps.Result res = MarginalizedIps.estimate(clusters, rewards, pb, pt, 10.0);
        TestAssert.assertNear(0.8, res.estimate, 1e-12, "MIPS exact value");
        TestAssert.assertNear(0.8, res.selfNormalized, 1e-12, "SNMIPS exact value");
        TestAssert.assertTrue(res.effectiveSampleSize > 0.0, "MIPS ESS positive");
    }

    private static void testMrdr() {
        int[] a = {0, 1, 0, 1};
        double[] r = {1.0, 0.2, 0.8, 0.4};
        double[] pLog = {0.5, 0.5, 0.5, 0.5};
        double[][] tp = {{0.7, 0.3}, {0.7, 0.3}, {0.7, 0.3}, {0.7, 0.3}};
        double[][] q = {{0.9, 0.3}, {0.9, 0.3}, {0.9, 0.3}, {0.9, 0.3}};
        MoreRobustDoublyRobust.Result res = MoreRobustDoublyRobust.estimate(a, r, pLog, tp, q, 2.0);
        TestAssert.assertFinite(res.estimate, "MRDR finite estimate");
        TestAssert.assertTrue(res.shrinkageFactor > 0.0 && res.shrinkageFactor <= 1.0, "Shrinkage bounded");
        double lam = MoreRobustDoublyRobust.selectLambda(a, r, pLog, tp, q, new double[]{0.5, 1.0, 5.0, 20.0});
        TestAssert.assertTrue(lam >= 0.5, "Selected lambda from grid");
    }

    private static void testBalanceWeighted() {
        int[] a = {0, 1, 0, 1, 0, 1};
        double[] r = {1.0, 0.0, 0.8, 0.2, 0.9, 0.1};
        double[] pLog = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
        double[][] tp = {{0.6, 0.4}, {0.6, 0.4}, {0.6, 0.4}, {0.6, 0.4}, {0.6, 0.4}, {0.6, 0.4}};
        double[][] feat = {{1, 0}, {0, 1}, {1, 0.2}, {0.1, 1}, {0.9, 0.1}, {0.2, 0.8}};
        BalanceWeightedOpe.Result res = BalanceWeightedOpe.estimate(a, r, pLog, tp, feat, 0.1, 50);
        TestAssert.assertFinite(res.estimate, "Balance-weighted OPE finite");
        TestAssert.assertTrue(res.effectiveSampleSize >= 1.0, "Balance-weighted ESS >= 1");
    }

    private static void testCrossFittedDr() {
        Random rng = new Random(99L);
        int n = 60;
        double[][] x = new double[n][2];
        int[] a = new int[n];
        double[] r = new double[n];
        double[] pLog = new double[n];
        double[][] tp = new double[n][2];
        for (int i = 0; i < n; i++) {
            x[i][0] = 1.0;
            x[i][1] = rng.nextGaussian();
            a[i] = i % 2;
            pLog[i] = 0.5;
            tp[i][0] = 0.8;
            tp[i][1] = 0.2;
            r[i] = a[i] == 0 ? 0.9 : 0.1;
        }
        CrossFittedDr.Result res = CrossFittedDr.estimate(x, a, r, pLog, tp, 3, 1.0);
        TestAssert.assertNear(0.74, res.estimate, 0.15, "Cross-fitted DR near true value 0.74");
        TestAssert.assertEquals(3, res.foldEstimates.length, "3 fold estimates returned");
    }
}
