package com.grindbandit;

import com.grindbandit.portfolio.DrawdownAnalyzer;
import com.grindbandit.portfolio.KellyCriterion;
import com.grindbandit.portfolio.RiskParityAllocator;
import com.grindbandit.privacy.DifferentialPrivacyNoise;
import com.grindbandit.privacy.HistogramDpMechanism;
import com.grindbandit.privacy.PrivacyBudgetAccountant;
import com.grindbandit.privacy.RandomizedResponse;
import com.grindbandit.prob.DirichletDistribution;
import com.grindbandit.prob.EmpiricalCdf;
import com.grindbandit.prob.ImportanceSampler;
import com.grindbandit.prob.PoissonProcess;

import java.util.Random;

/**
 * Unit tests for privacy, portfolio risk, and probability utilities.
 */
public final class PrivacyPortfolioProbTest {

    public static void runAll() {
        testPrivacy();
        testPortfolio();
        testProb();
    }

    private static void testPrivacy() {
        Random rng = new Random(42L);
        double noisyMean = DifferentialPrivacyNoise.privatizeBoundedMean(
                new double[]{0.5, 0.5, 0.5, 0.5, 0.5}, 0.0, 1.0, 10.0, rng);
        TestAssert.assertFinite(noisyMean, "DP mean is finite");

        PrivacyBudgetAccountant acc = new PrivacyBudgetAccountant(2.0, 1e-5);
        TestAssert.assertTrue(acc.consume(1.0, 5e-6), "First query allowed");
        TestAssert.assertFalse(acc.consume(1.5, 0.0), "Over-budget query denied");
        TestAssert.assertEquals(1, acc.queryCount(), "One accepted query");

        RandomizedResponse rr = new RandomizedResponse(2.0);
        int pBit = rr.perturb(1, rng);
        TestAssert.assertTrue(pBit == 0 || pBit == 1, "Binary response");
        TestAssert.assertInRange(rr.debiasMean(0.7), 0.0, 1.0, "Debiased mean in [0,1]");

        double[] dist = HistogramDpMechanism.privatizeDistribution(new int[]{10, 20, 30}, 5.0, rng);
        TestAssert.assertNear(1.0, dist[0] + dist[1] + dist[2], 1e-12, "DP histogram sums to 1");
    }

    private static void testPortfolio() {
        TestAssert.assertNear(0.2, KellyCriterion.binaryKellyFraction(0.6, 1.0), 1e-12, "Even-odds Kelly");
        TestAssert.assertNear(0.1, KellyCriterion.fractionalBinaryKelly(0.6, 1.0, 0.5), 1e-12, "Half Kelly");

        DrawdownAnalyzer.DrawdownMetrics dd =
                DrawdownAnalyzer.analyze(new double[]{100.0, 120.0, 90.0, 110.0, 130.0});
        TestAssert.assertNear(0.25, dd.maxDrawdown, 1e-12, "Max drawdown 25%");
        TestAssert.assertEquals(2, dd.maxDrawdownDuration, "Drawdown duration 2 steps");

        double[] iv = RiskParityAllocator.inverseVolatilityWeights(new double[]{0.1, 0.2});
        TestAssert.assertNear(2.0 / 3.0, iv[0], 1e-12, "Lower vol gets 2x weight");
    }

    private static void testProb() {
        EmpiricalCdf ecdf = new EmpiricalCdf(new double[]{1.0, 2.0, 3.0, 4.0});
        TestAssert.assertNear(0.5, ecdf.evaluate(2.0), 1e-12, "ECDF(2) = 0.5");
        TestAssert.assertNear(2.5, ecdf.quantile(0.5), 1e-12, "Median = 2.5");
        TestAssert.assertNear(0.0, EmpiricalCdf.ksStatistic(ecdf, ecdf), 1e-12, "KS self-distance = 0");

        DirichletDistribution dir = new DirichletDistribution(new double[]{2.0, 3.0, 5.0});
        double[] draw = dir.sample(new Random(7L));
        TestAssert.assertNear(1.0, draw[0] + draw[1] + draw[2], 1e-12, "Dirichlet sample sums to 1");

        PoissonProcess pp = new PoissonProcess(3.0);
        int cnt = pp.sampleCount(2.0, new Random(11L));
        TestAssert.assertTrue(cnt >= 0, "Non-negative Poisson count");
        double[] arrivals = pp.sampleArrivalTimes(5, new Random(11L));
        TestAssert.assertTrue(arrivals[4] > arrivals[0], "Monotone arrival times");

        ImportanceSampler.Estimate est = ImportanceSampler.estimateSelfNormalized(
                new double[]{1.0, 2.0, 3.0}, new double[]{1.0, 1.0, 1.0});
        TestAssert.assertNear(2.0, est.value, 1e-12, "Uniform SNIS mean");
        TestAssert.assertNear(3.0, est.ess, 1e-12, "Uniform SNIS ESS = n");
    }
}
