package com.grindbandit;

import com.grindbandit.data.DataImputer;
import com.grindbandit.data.OutlierClipper;
import com.grindbandit.data.ReservoirSampler;
import com.grindbandit.data.StratifiedSplitter;
import com.grindbandit.data.TimeSeriesSplitter;
import com.grindbandit.evaluation.AbTestAnalyzer;
import com.grindbandit.evaluation.ExperimentRegistry;
import com.grindbandit.evaluation.HyperparameterGrid;
import com.grindbandit.evaluation.ParetoFrontier;
import com.grindbandit.evaluation.SequentialSprt;
import com.grindbandit.metrics.ClassificationMetrics;
import com.grindbandit.metrics.FairnessMetrics;
import com.grindbandit.metrics.RankingMetrics;
import com.grindbandit.metrics.RegressionMetrics;
import com.grindbandit.metrics.RegretMetrics;
import java.util.List;
import java.util.Map;

/**
 * Tests for metrics, data splitting/preprocessing, and evaluation orchestration.
 */
public final class MetricsDataEvalTest {

    private MetricsDataEvalTest() {
    }

    public static void runAll() {
        testMetrics();
        testDataUtilities();
        testEvaluationUtilities();
    }

    private static void testMetrics() {
        double[] probs = {0.1, 0.2, 0.8, 0.9};
        double[] labels = {0, 0, 1, 1};
        ClassificationMetrics.ConfusionMatrix cm = ClassificationMetrics.confusionMatrix(probs, labels, 0.5);
        TestAssert.assertNear(1.0, cm.accuracy(), 1e-12, "cm acc=1");
        TestAssert.assertNear(1.0, cm.f1(), 1e-12, "cm f1=1");
        TestAssert.assertNear(1.0, cm.mcc(), 1e-12, "cm mcc=1");
        TestAssert.assertNear(1.0, ClassificationMetrics.rocAuc(probs, labels), 1e-12, "perfect rocAuc");
        TestAssert.assertNear(1.0, ClassificationMetrics.averagePrecision(probs, labels), 1e-12, "perfect ap");

        RegressionMetrics.RegressionSummary rs = RegressionMetrics.evaluate(
                new double[]{1, 2, 3, 4}, new double[]{1, 2, 3, 4});
        TestAssert.assertNear(0.0, rs.rmse(), 1e-12, "zero rmse");
        TestAssert.assertNear(1.0, rs.rSquared(), 1e-12, "perfect r2");

        TestAssert.assertNear(1.0, RankingMetrics.ndcgAtK(new double[]{3, 2, 1, 0}, 3), 1e-12, "ideal ndcg=1");
        TestAssert.assertNear(0.5, RankingMetrics.reciprocalRank(new boolean[]{false, true, false}), 1e-12, "mrr=0.5");

        RegretMetrics.RegretSummary reg = RegretMetrics.evaluate(new double[]{0.5, 1.0, 0.5}, new double[]{1.0, 1.0, 1.0});
        TestAssert.assertNear(1.0, reg.cumulativeRegret(), 1e-12, "cum regret=1");
        TestAssert.assertNear(1.0 / 3.0, reg.optimalActionRate(), 1e-12, "opt action rate");

        FairnessMetrics.FairnessReport fr = FairnessMetrics.analyze(
                new String[]{"A", "A", "B", "B"}, new double[]{0.8, 0.8, 0.2, 0.2}, new double[]{1, 1, 0, 0}, 0.5);
        TestAssert.assertNear(1.0, fr.demographicParityGap(), 1e-12, "dp gap=1");
    }

    private static void testDataUtilities() {
        int[] labels = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
        StratifiedSplitter.Split sp = StratifiedSplitter.trainTestSplit(labels, 0.33, 42L);
        TestAssert.assertEquals(12, sp.trainIndices().length + sp.testIndices().length, "split covers all");
        List<StratifiedSplitter.Split> folds = StratifiedSplitter.kFold(labels, 3, 42L);
        TestAssert.assertEquals(3, folds.size(), "3 folds");

        TestAssert.assertEquals(3, TimeSeriesSplitter.expandingWindow(10, 4, 2, 2).size(), "expanding splits");
        TestAssert.assertEquals(3, TimeSeriesSplitter.rollingWindow(10, 4, 2, 2).size(), "rolling splits");

        ReservoirSampler<Integer> sampler = new ReservoirSampler<>(5, 99L);
        for (int i = 0; i < 100; i++) {
            sampler.offer(i);
        }
        TestAssert.assertEquals(5, sampler.sample().size(), "reservoir capped at 5");
        TestAssert.assertEquals(100L, sampler.seenCount(), "reservoir seen=100");

        double[][] withNan = {{1.0, Double.NaN}, {3.0, 4.0}, {5.0, 6.0}};
        double[][] imputed = new DataImputer(DataImputer.Strategy.MEAN).fitTransform(withNan);
        TestAssert.assertNear(5.0, imputed[0][1], 1e-12, "mean imputer fills 5.0");

        OutlierClipper clipper = new OutlierClipper(10.0, 90.0).fit(new double[][]{{0}, {1}, {2}, {3}, {100}});
        double[][] clipped = clipper.transform(new double[][]{{-10}, {200}});
        TestAssert.assertTrue(clipped[0][0] >= 0.0 && clipped[1][0] <= 100.0, "clipped within bounds");
    }

    private static void testEvaluationUtilities() {
        List<ParetoFrontier.Point> pts = List.of(
                new ParetoFrontier.Point("p1", new double[]{1.0, 5.0}),
                new ParetoFrontier.Point("p2", new double[]{3.0, 3.0}),
                new ParetoFrontier.Point("p3", new double[]{2.0, 2.0}), // dominated by p2
                new ParetoFrontier.Point("p4", new double[]{5.0, 1.0}));
        List<ParetoFrontier.Point> front = ParetoFrontier.extractFront(pts);
        TestAssert.assertEquals(3, front.size(), "3 non-dominated points");
        TestAssert.assertTrue(ParetoFrontier.hypervolume2D(front, new double[]{0.0, 0.0}) > 0.0, "hv > 0");

        SequentialSprt sprt = new SequentialSprt(0.4, 0.7, 0.05, 0.1);
        SequentialSprt.Decision dec = SequentialSprt.Decision.CONTINUE;
        for (int i = 0; i < 30 && dec == SequentialSprt.Decision.CONTINUE; i++) {
            dec = sprt.update(true);
        }
        TestAssert.assertEquals(SequentialSprt.Decision.ACCEPT_H1, dec, "sprt accepts H1 on all 1s");

        AbTestAnalyzer.AbReport ab = AbTestAnalyzer.analyze(50, 100, 75, 100, 0.5, 0.05);
        TestAssert.assertTrue(ab.significant(), "ab detects 25pp lift");
        TestAssert.assertFalse(ab.srmWarning(), "50/50 split no SRM");
        TestAssert.assertTrue(ab.bayesianProbTreatmentWins() > 0.99, "bayesian win prob high");

        ExperimentRegistry reg = new ExperimentRegistry();
        reg.record(new ExperimentRegistry.RunRecord("r1", "linucb", 1L, Map.of("alpha", "0.5"), Map.of("reward", 0.72), "OK"));
        reg.record(new ExperimentRegistry.RunRecord("r2", "lints", 1L, Map.of("v", "1.0"), Map.of("reward", 0.81), "OK"));
        TestAssert.assertEquals("r2", reg.topKByMetric("reward", 1, true).get(0).runId(), "top run is r2");

        HyperparameterGrid grid = new HyperparameterGrid()
                .addDoubles("alpha", 0.1, 0.5, 1.0)
                .addInts("horizon", 100, 200);
        TestAssert.assertEquals(6, grid.totalCombinations(), "grid 3x2=6");
        TestAssert.assertEquals(6, grid.expand().size(), "expanded size=6");
    }
}
