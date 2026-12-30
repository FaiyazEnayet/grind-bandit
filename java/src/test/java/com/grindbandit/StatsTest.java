package com.grindbandit;

import com.grindbandit.stats.BootstrapResampler;
import com.grindbandit.stats.CorrelationSuite;
import com.grindbandit.stats.HypothesisTests;
import com.grindbandit.stats.InformationTheory;
import com.grindbandit.stats.KernelDensityEstimator;
import com.grindbandit.stats.MultipleTesting;
import com.grindbandit.stats.OutlierDiagnostics;
import com.grindbandit.stats.PowerAnalysis;
import com.grindbandit.stats.ProbabilityDistributions;
import com.grindbandit.stats.TimeSeriesDiagnostics;
import com.grindbandit.math.DescriptiveStats;

/**
 * Unit and property tests for com.grindbandit.stats.
 */
public final class StatsTest {

    private StatsTest() {
    }

    public static void runAll() {
        testDistributions();
        testHypothesisTests();
        testMultipleTesting();
        testBootstrap();
        testPowerAnalysis();
        testCorrelations();
        testKde();
        testOutliers();
        testTimeSeries();
        testInformationTheory();
    }

    private static void testDistributions() {
        TestAssert.assertNear(0.0, ProbabilityDistributions.logGamma(1.0), 1e-10, "logGamma(1)");
        TestAssert.assertNear(0.0, ProbabilityDistributions.logGamma(2.0), 1e-10, "logGamma(2)");
        TestAssert.assertNear(Math.log(120.0), ProbabilityDistributions.logGamma(6.0), 1e-9, "logGamma(6)=log(5!)");
        TestAssert.assertNear(0.5, ProbabilityDistributions.studentTCdf(0.0, 10.0), 1e-12, "t CDF(0)");
        double t975 = ProbabilityDistributions.studentTInvCdf(0.975, 10.0);
        TestAssert.assertNear(2.2281388519649385, t975, 1e-5, "t inv 97.5% df=10");
        TestAssert.assertNear(0.975, ProbabilityDistributions.studentTCdf(t975, 10.0), 1e-6, "t CDF roundtrip");
        double chi95 = ProbabilityDistributions.chiSquaredInvCdf(0.95, 2.0);
        TestAssert.assertNear(5.991464547107979, chi95, 1e-4, "chi2 inv 95% df=2");
        TestAssert.assertNear(0.5, ProbabilityDistributions.betaCdf(0.5, 1.0, 1.0), 1e-10, "Beta(1,1) uniform");
        TestAssert.assertNear(0.5, ProbabilityDistributions.binomialCdf(2, 5, 0.5), 1e-10, "Binom(5,0.5) <= 2");
        TestAssert.assertNear(Math.exp(-2.0), ProbabilityDistributions.poissonPmf(0, 2.0), 1e-12, "Poisson(2) k=0");
        double[] cp = ProbabilityDistributions.clopperPearsonCi(10, 20, 0.05);
        TestAssert.assertTrue(cp[0] < 0.5 && cp[1] > 0.5, "CP CI brackets 0.5");
        double[] wilson = ProbabilityDistributions.wilsonScoreCi(10, 20, 0.05);
        TestAssert.assertNear(0.5, 0.5 * (wilson[0] + wilson[1]), 1e-6, "Wilson CI centered at 0.5");
    }

    private static void testHypothesisTests() {
        double[] a = {1.1, 1.2, 1.0, 1.3, 1.15, 1.25, 1.05, 1.18};
        double[] b = {0.1, 0.2, 0.0, 0.3, 0.15, 0.25, 0.05, 0.18};
        HypothesisTests.TestResult one = HypothesisTests.oneSampleTTest(a, 0.0, 0.05);
        TestAssert.assertTrue(one.rejectAt05(), "one-sample rejects mu=0");
        HypothesisTests.TestResult paired = HypothesisTests.pairedTTest(a, b, 0.05);
        TestAssert.assertNear(1.0, paired.estimate(), 1e-12, "paired mean diff");
        TestAssert.assertTrue(paired.pValue() < 1e-6, "paired rejects equal");
        HypothesisTests.TestResult welch = HypothesisTests.welchTTest(a, b, 0.05);
        TestAssert.assertTrue(welch.rejectAt05(), "welch rejects equal");
        HypothesisTests.TestResult prop = HypothesisTests.twoProportionZTest(80, 100, 40, 100, 0.05);
        TestAssert.assertTrue(prop.rejectAt05(), "two-prop rejects equal");
        HypothesisTests.TestResult mwu = HypothesisTests.mannWhitneyU(a, b);
        TestAssert.assertTrue(mwu.rejectAt05(), "mann-whitney rejects equal");
        HypothesisTests.TestResult gof = HypothesisTests.chiSquaredGoodnessOfFit(
                new double[]{25, 25, 25, 25}, new double[]{25, 25, 25, 25});
        TestAssert.assertNear(0.0, gof.statistic(), 1e-12, "gof exact match");
        TestAssert.assertNear(1.0, gof.pValue(), 1e-12, "gof p=1");
        HypothesisTests.TestResult ks = HypothesisTests.kolmogorovSmirnovTwoSample(a, b);
        TestAssert.assertNear(1.0, ks.statistic(), 1e-12, "ks disjoint samples");
        HypothesisTests.TestResult mc = HypothesisTests.mcNemarExact(18, 2);
        TestAssert.assertTrue(mc.rejectAt05(), "mcnemar rejects symmetry");
        TestAssert.assertTrue(HypothesisTests.cohensD(a, b) > 5.0, "large cohens d");
    }

    private static void testMultipleTesting() {
        double[] raw = {0.001, 0.02, 0.04, 0.2, 0.8};
        for (MultipleTesting.Method m : MultipleTesting.Method.values()) {
            MultipleTesting.AdjustmentResult res = MultipleTesting.adjust(raw, 0.05, m);
            TestAssert.assertEquals(raw.length, res.adjustedPValues().length, "adj length " + m);
            for (int i = 0; i < raw.length; i++) {
                TestAssert.assertInRange(res.adjustedPValues()[i], raw[i] - 1e-12, 1.0, "adj bounds " + m);
            }
        }
        double[] bonf = MultipleTesting.bonferroni(raw);
        double[] holm = MultipleTesting.holm(raw);
        double[] bh = MultipleTesting.benjaminiHochberg(raw);
        for (int i = 0; i < raw.length; i++) {
            TestAssert.assertTrue(bh[i] <= holm[i] + 1e-12, "BH <= Holm");
            TestAssert.assertTrue(holm[i] <= bonf[i] + 1e-12, "Holm <= Bonferroni");
        }
    }

    private static void testBootstrap() {
        double[] data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
        BootstrapResampler.BootstrapResult pct = BootstrapResampler.percentile(
                data, DescriptiveStats::mean, 400, 0.05, 42L);
        TestAssert.assertNear(5.5, pct.estimate(), 1e-12, "bootstrap estimate");
        TestAssert.assertTrue(pct.ciLower() < 5.5 && pct.ciUpper() > 5.5, "pct CI brackets mean");
        BootstrapResampler.BootstrapResult bca = BootstrapResampler.bca(
                data, DescriptiveStats::mean, 400, 0.05, 42L);
        TestAssert.assertTrue(bca.ciLower() < 5.5 && bca.ciUpper() > 5.5, "bca CI brackets mean");
        BootstrapResampler.BootstrapResult jk = BootstrapResampler.jackknife(data, DescriptiveStats::mean, 0.05);
        TestAssert.assertNear(0.0, jk.bias(), 1e-12, "jackknife unbiased for mean");
        double pDiff = BootstrapResampler.permutationTestMeanDiff(
                new double[]{10, 11, 12, 13, 14}, new double[]{1, 2, 3, 4, 5}, 300, 7L);
        TestAssert.assertTrue(pDiff < 0.05, "permutation detects strong shift");
    }

    private static void testPowerAnalysis() {
        PowerAnalysis.SampleSizePlan propPlan = PowerAnalysis.twoProportionSampleSize(0.5, 0.05, 0.05, 0.80, true);
        TestAssert.assertTrue(propPlan.sampleSizePerArm() > 1000 && propPlan.sampleSizePerArm() < 2000,
                "two-prop n ~ 1565");
        double achievedPower = PowerAnalysis.twoProportionPower(0.5, 0.05, propPlan.sampleSizePerArm(), 0.05, true);
        TestAssert.assertTrue(achievedPower >= 0.79, "achieved power >= 0.79");
        PowerAnalysis.SampleSizePlan meanPlan = PowerAnalysis.twoMeanSampleSize(0.5, 0.05, 0.80, true);
        TestAssert.assertInRange(meanPlan.sampleSizePerArm(), 55, 70, "two-mean d=0.5 n ~ 63");
        double mde = PowerAnalysis.minimumDetectableEffectTwoMean(1.0, meanPlan.sampleSizePerArm(), 0.05, 0.80, true);
        TestAssert.assertNear(0.5, mde, 0.05, "MDE near 0.5");
    }

    private static void testCorrelations() {
        double[] x = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        double[] y = {1.0, 4.0, 9.0, 16.0, 25.0, 36.0};
        TestAssert.assertNear(1.0, CorrelationSuite.spearman(x, y), 1e-12, "monotone spearman=1");
        TestAssert.assertNear(1.0, CorrelationSuite.kendallTauB(x, y), 1e-12, "monotone kendall=1");
        TestAssert.assertTrue(CorrelationSuite.distanceCorrelation(x, y) > 0.9, "strong dCor");
        double[] ci = CorrelationSuite.pearsonCi(0.5, 30, 0.05);
        TestAssert.assertTrue(ci[0] < 0.5 && ci[1] > 0.5, "pearson CI brackets 0.5");
        double[][] mat = {{1, 2, 10}, {2, 4, 8}, {3, 6, 6}, {4, 8, 4}};
        double[][] corr = CorrelationSuite.correlationMatrix(mat);
        TestAssert.assertNear(1.0, corr[0][1], 1e-12, "corr matrix +1");
        TestAssert.assertNear(-1.0, corr[0][2], 1e-12, "corr matrix -1");
    }

    private static void testKde() {
        double[] samples = {-2.0, -1.0, 0.0, 0.5, 1.0, 2.0};
        for (KernelDensityEstimator.Kernel k : KernelDensityEstimator.Kernel.values()) {
            KernelDensityEstimator kde = new KernelDensityEstimator(samples, 0.8, k);
            TestAssert.assertTrue(kde.density(0.0) > 0.0, "positive density " + k);
            TestAssert.assertInRange(kde.cdf(0.0), 0.1, 0.9, "cdf interior " + k);
            double[] grid = kde.uniformGrid(15, 2.0);
            TestAssert.assertEquals(15, kde.densityGrid(grid).length, "grid length " + k);
        }
    }

    private static void testOutliers() {
        double[] v = {10, 10.1, 9.9, 10.2, 9.8, 10.0, 50.0};
        OutlierDiagnostics.OutlierReport iqr = OutlierDiagnostics.iqrFences(v, 1.5);
        TestAssert.assertEquals(1, iqr.outlierCount(), "iqr detects 50");
        OutlierDiagnostics.OutlierReport mz = OutlierDiagnostics.modifiedZScore(v, 3.5);
        TestAssert.assertEquals(1, mz.outlierCount(), "mod z detects 50");
        double[] w = OutlierDiagnostics.winsorize(v, 10.0, 90.0);
        TestAssert.assertTrue(w[6] < 50.0, "winsorize caps extreme");
        TestAssert.assertTrue(OutlierDiagnostics.skewness(v) > 1.0, "positive skew");
        TestAssert.assertTrue(OutlierDiagnostics.excessKurtosis(v) > 1.0, "positive excess kurtosis");
    }

    private static void testTimeSeries() {
        double[] s = new double[40];
        for (int i = 0; i < 20; i++) {
            s[i] = 0.0 + (i % 2 == 0 ? 0.1 : -0.1);
        }
        for (int i = 20; i < 40; i++) {
            s[i] = 5.0 + (i % 2 == 0 ? 0.1 : -0.1);
        }
        TestAssert.assertNear(1.0, TimeSeriesDiagnostics.autocorrelation(s, 0), 1e-12, "lag 0 acf=1");
        TestAssert.assertEquals(5, TimeSeriesDiagnostics.acf(s, 4).length, "acf length");
        TimeSeriesDiagnostics.ChangePointResult cp = TimeSeriesDiagnostics.cusumChangePoint(s);
        TestAssert.assertEquals(20, cp.index(), "cusum finds shift at 20");
        TestAssert.assertTrue(cp.significantAt05(), "cusum significant");
        TestAssert.assertEquals(40, TimeSeriesDiagnostics.rollingMean(s, 5).length, "rolling mean len");
        TestAssert.assertEquals(40, TimeSeriesDiagnostics.ewma(s, 0.3).length, "ewma len");
        TestAssert.assertTrue(TimeSeriesDiagnostics.runsTest(s).rejectAt05(), "runs detects shift");
        TestAssert.assertTrue(TimeSeriesDiagnostics.ljungBox(s, 4).rejectAt05(), "ljung-box detects shift");
    }

    private static void testInformationTheory() {
        double[] u = {0.25, 0.25, 0.25, 0.25};
        double[] p = {0.7, 0.1, 0.1, 0.1};
        TestAssert.assertNear(2.0, InformationTheory.shannonEntropyBits(u), 1e-12, "uniform 4-arm entropy=2 bits");
        TestAssert.assertNear(1.0, InformationTheory.normalizedEntropy(u), 1e-12, "normalized entropy=1");
        TestAssert.assertNear(0.0, InformationTheory.klDivergence(u, u), 1e-12, "KL(u||u)=0");
        TestAssert.assertTrue(InformationTheory.klDivergence(p, u) > 0.0, "KL(p||u)>0");
        TestAssert.assertNear(InformationTheory.jensenShannonDivergence(p, u),
                InformationTheory.jensenShannonDivergence(u, p), 1e-12, "JS symmetric");
        TestAssert.assertInRange(InformationTheory.totalVariationDistance(p, u), 0.0, 1.0, "TV bounds");
        TestAssert.assertInRange(InformationTheory.hellingerDistance(p, u), 0.0, 1.0, "Hellinger bounds");
        TestAssert.assertNear(InformationTheory.klDivergence(p, u),
                InformationTheory.renyiDivergence(p, u, 1.0), 1e-12, "Renyi(1)=KL");
        TestAssert.assertNear(0.0, InformationTheory.chiSquaredDivergence(u, u), 1e-12, "chi2 div=0");
        TestAssert.assertNear(0.0, InformationTheory.populationStabilityIndex(u, u), 1e-12, "PSI=0");
        double[][] joint = {{50, 0}, {0, 50}};
        TestAssert.assertNear(Math.log(2.0), InformationTheory.mutualInformation(joint), 1e-12, "MI=ln(2)");
    }
}
