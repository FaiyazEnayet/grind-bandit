package com.grindbandit;

import com.grindbandit.anomaly.EmaDriftDetector;
import com.grindbandit.anomaly.MultivariateMahalanobis;
import com.grindbandit.anomaly.SeasonalResidualDetector;
import com.grindbandit.anomaly.ZScoreDetector;
import com.grindbandit.attribution.LastTouchAttribution;
import com.grindbandit.attribution.MarkovChainAttribution;
import com.grindbandit.attribution.ShapleyBanditAttribution;
import com.grindbandit.attribution.TimeDecayAttribution;
import com.grindbandit.bandits.contextual.ext.ArmDropoutLinUcb;
import com.grindbandit.bandits.contextual.ext.LogisticThompsonSampling;
import com.grindbandit.bandits.contextual.ext.NeuralBanditMlp;
import com.grindbandit.bandits.contextual.ext.RidgeBandit;
import com.grindbandit.bandits.thompson.BetaThompsonBandit;
import com.grindbandit.bandits.thompson.GaussianThompsonBandit;
import com.grindbandit.experiment.ab.BootstrapDiffEstimator;
import com.grindbandit.experiment.ab.MultipleTestingCorrection;
import com.grindbandit.experiment.ab.PowerCalculator;
import com.grindbandit.experiment.ab.SequentialSprt;
import com.grindbandit.fairness.DemographicParityMetric;
import com.grindbandit.fairness.EqualizedOddsEvaluator;
import com.grindbandit.fairness.FairActionReweighter;
import com.grindbandit.fairness.IndividualFairnessAudit;
import com.grindbandit.features.selection.PearsonCorrelationSelector;
import com.grindbandit.features.selection.VarianceThresholdSelector;
import com.grindbandit.monitoring.DriftDashboardBuilder;
import com.grindbandit.monitoring.HealthCheckRegistry;
import com.grindbandit.monitoring.MetricAlertEvaluator;
import com.grindbandit.monitoring.SloBudgetTracker;
import com.grindbandit.policy.audit.ActionCoverageAudit;
import com.grindbandit.policy.audit.PolicyMonotonicityCheck;
import com.grindbandit.policy.audit.PropensityClipAnalyzer;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Unit tests covering fairness, anomaly detection, attribution, monitoring,
 * A/B experimentation, policy audits, feature selection, and Thompson/contextual bandits.
 */
public final class Wave4ExtendedTest {

    private Wave4ExtendedTest() {}

    public static void runAll() {
        testFairness();
        testAnomaly();
        testAttribution();
        testMonitoring();
        testAbTesting();
        testPolicyAudit();
        testFeatureSelection();
        testBanditsExt();
    }

    private static void testFairness() {
        DemographicParityMetric.Report dp = DemographicParityMetric.evaluate(
                new String[]{"A", "A", "B", "B"}, new int[]{1, 1, 1, 0});
        TestAssert.assertNear(0.5, dp.maxDifference, 1e-12, "DP diff = 0.5");
        TestAssert.assertFalse(dp.passesFourFifthsRule(), "Fails 4/5 rule at 0.5");

        EqualizedOddsEvaluator.Report eo = EqualizedOddsEvaluator.evaluate(
                new String[]{"A", "A", "B", "B"}, new int[]{1, 0, 1, 0}, new int[]{1, 0, 1, 0});
        TestAssert.assertNear(0.0, eo.equalizedOddsGap, 1e-12, "Perfect classifier zero EO gap");

        IndividualFairnessAudit.Summary ind = IndividualFairnessAudit.audit(
                new double[][]{{0, 0}, {1, 0}}, new double[][]{{0.5, 0.5}, {0.6, 0.4}}, 0.5);
        TestAssert.assertEquals(0, ind.violationCount, "Lipschitz satisfied");

        double[] w = FairActionReweighter.computeWeights(new String[]{"A", "A", "B", "B"}, new int[]{1, 0, 1, 0});
        TestAssert.assertNear(1.0, w[0], 1e-12, "Balanced strata weight = 1");
    }

    private static void testAnomaly() {
        ZScoreDetector z = new ZScoreDetector(3.0);
        for (int i = 0; i < 30; i++) z.updateAndScore(i % 2 == 0 ? 9.9 : 10.1);
        TestAssert.assertTrue(z.isAnomaly(15.0), "Detects outlier at 15.0");

        EmaDriftDetector ema = new EmaDriftDetector(0.4, 0.05, 1.0);
        for (int i = 0; i < 10; i++) ema.observe(1.0);
        boolean alerted = false;
        for (int i = 0; i < 10; i++) alerted |= ema.observe(10.0);
        TestAssert.assertTrue(alerted, "EMA detects upward shift");

        double[] seasonal = new double[24];
        for (int i = 0; i < 24; i++) seasonal[i] = (i % 4 == 0) ? 10.0 : 1.0;
        seasonal[13] = 25.0;
        boolean[] flags = SeasonalResidualDetector.detect(seasonal, 4, 2.5);
        TestAssert.assertTrue(flags[13], "Seasonal detector flags spike");

        MultivariateMahalanobis md = new MultivariateMahalanobis(
                new double[][]{{0, 0}, {1, 0}, {0, 1}, {-1, 0}, {0, -1}}, 1e-3);
        TestAssert.assertTrue(md.distance(new double[]{10, 10}) > md.distance(new double[]{0, 0}), "Outlier larger Mahalanobis");
    }

    private static void testAttribution() {
        double[] shap = ShapleyBanditAttribution.compute(3, mask -> Integer.bitCount(mask) * 2.0);
        TestAssert.assertNear(0.0, ShapleyBanditAttribution.efficiencyGap(shap, 6.0, 0.0), 1e-12, "Shapley efficiency exact");
        TestAssert.assertNear(2.0, shap[0], 1e-12, "Symmetric additive Shapley = 2");

        List<List<String>> paths = List.of(List.of("a", "b"), List.of("a", "c"));
        double[] conv = {1.0, 1.0};
        TestAssert.assertNear(2.0, LastTouchAttribution.firstTouch(paths, conv).get("a"), 1e-12, "First touch credit");
        TestAssert.assertNear(1.0, LastTouchAttribution.lastTouch(paths, conv).get("b"), 1e-12, "Last touch credit");
        TestAssert.assertTrue(TimeDecayAttribution.attribute(paths, conv, 1.0).get("b") > 0.6, "Time decay favors last");

        Map<String, Double> mc = MarkovChainAttribution.attribute(
                List.of(List.of("a", "b"), List.of("a"), List.of("b")), new boolean[]{true, false, true});
        TestAssert.assertTrue(mc.get("b") >= mc.get("a"), "Markov credits converting channel");
    }

    private static void testMonitoring() {
        SloBudgetTracker slo = new SloBudgetTracker(0.99);
        for (int i = 0; i < 99; i++) slo.record(true);
        slo.record(false);
        TestAssert.assertNear(1.0, slo.burnRate(), 1e-12, "Exact 1x burn rate at 1% error");

        MetricAlertEvaluator eval = new MetricAlertEvaluator()
                .addRule("ess", 10.0, 1e9, MetricAlertEvaluator.Severity.CRITICAL);
        List<MetricAlertEvaluator.Alert> alerts = eval.evaluate(Map.of("ess", 4.0));
        TestAssert.assertEquals(1, alerts.size(), "Alert triggered below ESS floor");

        HealthCheckRegistry reg = new HealthCheckRegistry().register("ok", () -> true);
        TestAssert.assertTrue(reg.allHealthy(), "All healthy");

        Map<String, Double> metrics = new LinkedHashMap<>();
        metrics.put("ess", 4.0);
        String md = DriftDashboardBuilder.render("Status", metrics, slo, alerts);
        TestAssert.assertTrue(md.contains("CRITICAL"), "Dashboard lists critical alert");
    }

    private static void testAbTesting() {
        int n = PowerCalculator.sampleSizeForProportions(0.10, 0.15, 0.05, 0.80);
        TestAssert.assertTrue(n > 500 && n < 900, "Proportion sample size sane: " + n);
        double power = PowerCalculator.powerForProportions(0.10, 0.15, n, 0.05);
        TestAssert.assertTrue(power >= 0.79, "Power meets target");

        SequentialSprt sprt = new SequentialSprt(0.1, 0.4, 0.05, 0.05);
        SequentialSprt.Decision dec = SequentialSprt.Decision.CONTINUE;
        for (int i = 0; i < 20 && dec == SequentialSprt.Decision.CONTINUE; i++) {
            dec = sprt.observe(true);
        }
        TestAssert.assertEquals(SequentialSprt.Decision.REJECT_NULL, dec, "SPRT rejects null on strong signal");

        double[] pvals = {0.005, 0.02, 0.04, 0.20};
        double[] holm = MultipleTestingCorrection.holm(pvals);
        double[] bh = MultipleTestingCorrection.benjaminiHochberg(pvals);
        TestAssert.assertTrue(holm[0] >= bh[0], "Holm more conservative than BH");

        BootstrapDiffEstimator.Interval ci = BootstrapDiffEstimator.estimate(
                new double[]{1, 1.1, 0.9, 1.0}, new double[]{2, 2.1, 1.9, 2.0}, 200, 0.05, 42L);
        TestAssert.assertTrue(ci.lower > 0.5, "Bootstrap CI strictly positive");
    }

    private static void testPolicyAudit() {
        PropensityClipAnalyzer.CapRow[] rows = PropensityClipAnalyzer.analyze(
                new double[]{1.0, 2.0, 10.0, 20.0}, new double[]{1, 0, 1, 0}, new double[]{2.0, 5.0, 50.0});
        TestAssert.assertEquals(3, rows.length, "3 cap rows");
        TestAssert.assertTrue(rows[0].clippedFraction > rows[2].clippedFraction, "Tighter cap clips more");

        ActionCoverageAudit.Report cov = ActionCoverageAudit.evaluate(new int[]{0, 0, 0, 1}, 2, 0.3);
        TestAssert.assertEquals(1, cov.starvedArms, "Arm 1 flagged as starved");

        PolicyMonotonicityCheck.Result mono = PolicyMonotonicityCheck.checkNonDecreasing(
                new double[]{0.1, 0.5, 0.9}, new double[]{0.2, 0.5, 0.8}, 1e-9);
        TestAssert.assertEquals(0, mono.violations, "Monotonic probabilities pass");
    }

    private static void testFeatureSelection() {
        double[][] mat = {{1.0, 0.0}, {1.0, 2.0}, {1.0, 4.0}};
        VarianceThresholdSelector vts = new VarianceThresholdSelector(0.1);
        vts.fit(mat);
        TestAssert.assertEquals(1, vts.selectedIndices().length, "Drops constant column");
        TestAssert.assertEquals(1, vts.selectedIndices()[0], "Keeps varying column");

        int[] top = PearsonCorrelationSelector.topK(new double[][]{{1, 5}, {2, 4}, {3, 5}, {4, 4}},
                new double[]{2, 4, 6, 8}, 1);
        TestAssert.assertEquals(0, top[0], "Top feature matches perfect correlation");
    }

    private static void testBanditsExt() {
        BetaThompsonBandit bt = new BetaThompsonBandit(2, 1.0, 1.0, 7L);
        for (int i = 0; i < 30; i++) { bt.update(0, false); bt.update(1, true); }
        TestAssert.assertTrue(bt.posteriorMean(1) > bt.posteriorMean(0), "BetaTS favors winning arm");

        GaussianThompsonBandit gt = new GaussianThompsonBandit(2, 0.0, 1.0, 0.5, 7L);
        for (int i = 0; i < 20; i++) { gt.update(0, -1.0); gt.update(1, 2.0); }
        TestAssert.assertTrue(gt.posteriorMean(1) > gt.posteriorMean(0), "GaussianTS favors winning arm");

        RidgeBandit rb = new RidgeBandit(2, 2, 1.0, 0.5);
        rb.update(new double[]{1, 0}, 0, 1.0);
        TestAssert.assertTrue(rb.score(new double[]{1, 0}, 0) > 0.0, "RidgeBandit positive score");

        LogisticThompsonSampling lts = new LogisticThompsonSampling(2, 2, 1.0, 9L);
        lts.update(new double[]{1, 1}, 1, 1.0);
        int arm = lts.selectAction(new double[]{1, 1});
        TestAssert.assertTrue(arm == 0 || arm == 1, "LogisticTS valid arm");

        ArmDropoutLinUcb drop = new ArmDropoutLinUcb(3, 2, 1.0, 0.5);
        drop.update(new double[]{1, 0}, 2, 1.0);
        TestAssert.assertEquals(2, drop.selectAction(new double[]{1, 0}, Set.of(2)), "Respects available mask");

        NeuralBanditMlp mlp = new NeuralBanditMlp(2, 8, 2, 0.0, 0.05, 5L);
        for (int i = 0; i < 40; i++) mlp.update(new double[]{1.0, -0.5}, 1, 1.0);
        TestAssert.assertEquals(2, mlp.predict(new double[]{1.0, -0.5}).length, "MLP outputs 2 arm scores");
    }
}
