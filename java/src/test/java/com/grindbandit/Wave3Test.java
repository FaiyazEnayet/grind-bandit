package com.grindbandit;

import com.grindbandit.bandits.constraints.BudgetedBandit;
import com.grindbandit.bandits.constraints.CooldownBandit;
import com.grindbandit.bandits.nonstationary.DiscountedUcb;
import com.grindbandit.bandits.nonstationary.Exp3SBandit;
import com.grindbandit.bandits.nonstationary.SlidingWindowUcb;
import com.grindbandit.reporting.HtmlSummaryReport;
import com.grindbandit.reporting.SvgCharts;
import com.grindbandit.stats.distributions.BetaDist;
import com.grindbandit.stats.distributions.ExponentialDist;
import com.grindbandit.stats.distributions.LogNormalDist;
import com.grindbandit.stats.distributions.NormalDist;
import com.grindbandit.stats.distributions.UniformDist;
import com.grindbandit.stats.distributions.WeibullDist;
import com.grindbandit.stats.nonparametric.MannWhitneyUTest;
import com.grindbandit.stats.nonparametric.SpearmanRankTest;
import com.grindbandit.stats.nonparametric.WilcoxonSignedRankTest;

import java.util.Random;

/**
 * Unit tests for continuous distributions, nonparametric tests, non-stationary
 * and constrained bandits, and SVG/HTML report rendering.
 */
public final class Wave3Test {

    public static void runAll() {
        testDistributions();
        testNonparametric();
        testNonstationaryAndConstrainedBandits();
        testReporting();
    }

    private static void testDistributions() {
        Random rng = new Random(42L);
        NormalDist n = new NormalDist(2.0, 3.0);
        TestAssert.assertNear(0.5, n.cdf(2.0), 1e-6, "Normal CDF at mean = 0.5");
        TestAssert.assertNear(9.0, n.variance(), 1e-12, "Normal variance");
        TestAssert.assertFinite(n.sample(rng), "Normal sample finite");

        UniformDist u = new UniformDist(1.0, 5.0);
        TestAssert.assertNear(0.5, u.cdf(3.0), 1e-12, "Uniform CDF midpoint");
        TestAssert.assertNear(3.0, u.mean(), 1e-12, "Uniform mean");

        ExponentialDist e = new ExponentialDist(2.0);
        TestAssert.assertNear(0.5, e.mean(), 1e-12, "Exp mean");
        TestAssert.assertNear(1.0 - Math.exp(-2.0), e.cdf(1.0), 1e-12, "Exp CDF");

        LogNormalDist ln = new LogNormalDist(0.0, 1.0);
        TestAssert.assertNear(1.0, ln.median(), 1e-12, "LogNormal median");
        TestAssert.assertTrue(ln.pdf(1.0) > 0.0, "Positive PDF");

        BetaDist b = new BetaDist(2.0, 2.0);
        TestAssert.assertNear(0.5, b.mean(), 1e-12, "Beta(2,2) mean");
        TestAssert.assertInRange(b.sample(rng), 0.0, 1.0, "Beta sample in [0,1]");

        WeibullDist w = new WeibullDist(1.0, 2.0);
        TestAssert.assertNear(2.0, w.mean(), 1e-6, "Weibull(1,2) reduces to Exp(0.5)");
    }

    private static void testNonparametric() {
        MannWhitneyUTest.Result mw = MannWhitneyUTest.test(
                new double[]{1, 2, 3, 4}, new double[]{10, 11, 12, 13});
        TestAssert.assertTrue(mw.pValueTwoSided < 0.05, "Mann-Whitney detects separation");

        double rho = SpearmanRankTest.correlation(
                new double[]{1, 2, 3, 4}, new double[]{10, 20, 30, 40});
        TestAssert.assertNear(1.0, rho, 1e-12, "Perfect monotone Spearman rho = 1");

        WilcoxonSignedRankTest.Result wx = WilcoxonSignedRankTest.test(
                new double[]{5, 6, 7, 8, 9}, new double[]{1, 2, 3, 4, 5});
        TestAssert.assertTrue(wx.pValueTwoSided < 0.1, "Wilcoxon detects paired shift");
    }

    private static void testNonstationaryAndConstrainedBandits() {
        SlidingWindowUcb sw = new SlidingWindowUcb(2, 10, 1.0);
        for (int t = 0; t < 10; t++) sw.update(0, 0.9);
        for (int t = 0; t < 10; t++) sw.update(1, 0.1);
        TestAssert.assertEquals(1, sw.windowMeans()[1] >= 0.0 ? 1 : 0, "Window means valid");

        DiscountedUcb ducb = new DiscountedUcb(2, 0.95, 1.0);
        ducb.update(0, 1.0);
        ducb.update(1, 0.0);
        TestAssert.assertEquals(0, ducb.selectArm(), "D-UCB prefers arm 0");

        Exp3SBandit exp3s = new Exp3SBandit(3, 0.1, 0.05, 7L);
        double[] p = exp3s.probabilities();
        TestAssert.assertNear(1.0, p[0] + p[1] + p[2], 1e-12, "EXP3.S probs sum to 1");
        int a = exp3s.selectArm();
        exp3s.update(a, 1.0, p[a]);

        CooldownBandit cd = new CooldownBandit(2, 1);
        int first = cd.selectBestEligible(new double[]{10.0, 5.0});
        int second = cd.selectBestEligible(new double[]{10.0, 5.0});
        TestAssert.assertEquals(0, first, "Picks arm 0 first");
        TestAssert.assertEquals(1, second, "Arm 0 on cooldown so picks arm 1");

        BudgetedBandit bb = new BudgetedBandit(new double[]{2.0, 5.0}, 6.0);
        TestAssert.assertEquals(0, bb.selectArm(new double[]{4.0, 5.0}), "Best value-per-cost arm 0");
        TestAssert.assertNear(4.0, bb.remainingBudget(), 1e-12, "Remaining budget updated");
    }

    private static void testReporting() {
        String line = SvgCharts.lineChart("Regret", new double[]{1, 2, 3, 2}, 400, 200, "#2563eb");
        TestAssert.assertTrue(line.startsWith("<svg") && line.contains("<polyline"), "Valid SVG line chart");
        String bar = SvgCharts.barChart("Rewards", new String[]{"a", "b"}, new double[]{0.5, 0.8}, 400, 200, "#10b981");
        TestAssert.assertTrue(bar.contains("<rect"), "Valid SVG bar chart");
        String rel = SvgCharts.reliabilityDiagram("Cal", new double[]{0.2, 0.8}, new double[]{0.25, 0.78}, 300);
        TestAssert.assertTrue(rel.contains("<circle"), "Valid SVG reliability diagram");

        String html = new HtmlSummaryReport("Run 1")
                .addKpi("Reward", "0.81")
                .addSection("Chart", line)
                .render();
        TestAssert.assertTrue(html.contains("<!doctype html>") && html.contains("0.81"), "Valid HTML summary");
    }
}
