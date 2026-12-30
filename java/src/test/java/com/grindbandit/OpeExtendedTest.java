package com.grindbandit;

import com.grindbandit.io.AuditLogStore;
import com.grindbandit.io.ColumnarTable;
import com.grindbandit.io.ConfigLoader;
import com.grindbandit.io.DiagnosticEventBus;
import com.grindbandit.model.LoggedRow;
import com.grindbandit.ope.CounterfactualReplay;
import com.grindbandit.ope.OverlapDiagnostics;
import com.grindbandit.ope.PropensityModel;
import com.grindbandit.ope.SensitivityAnalysis;
import com.grindbandit.ope.SlateOpeEstimators;
import com.grindbandit.ope.VarianceDecomposition;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Tests for extended OPE modules and IO utilities.
 */
public final class OpeExtendedTest {

    private OpeExtendedTest() {
    }

    public static void runAll() {
        testSlateOpe();
        testPropensityModel();
        testOverlapDiagnostics();
        testSensitivityAnalysis();
        testVarianceDecomposition();
        testCounterfactualReplay();
        testColumnarTable();
        testConfigLoader();
        testAuditLogStore();
        testEventBus();
    }

    private static void testSlateOpe() {
        List<SlateOpeEstimators.SlateRow> rows = List.of(
                new SlateOpeEstimators.SlateRow(
                        new int[]{0, 1}, new int[]{0, 1},
                        new double[]{0.5, 0.5}, new double[]{0.5, 0.5},
                        new double[]{1.0, 0.0}, 1.0),
                new SlateOpeEstimators.SlateRow(
                        new int[]{1, 0}, new int[]{0, 1},
                        new double[]{0.5, 0.5}, new double[]{0.5, 0.5},
                        new double[]{0.0, 1.0}, 0.0),
                new SlateOpeEstimators.SlateRow(
                        new int[]{0, 1}, new int[]{0, 1},
                        new double[]{0.5, 0.5}, new double[]{0.5, 0.5},
                        new double[]{0.5, 0.5}, 1.0));
        SlateOpeEstimators.SlateEstimate iips = SlateOpeEstimators.independentIps(rows, 10.0);
        SlateOpeEstimators.SlateEstimate pi = SlateOpeEstimators.pseudoInverse(rows, 10.0);
        SlateOpeEstimators.SlateEstimate jips = SlateOpeEstimators.jointIps(rows, 10.0);
        TestAssert.assertFinite(iips.value(), "iips finite");
        TestAssert.assertFinite(pi.value(), "pi finite");
        TestAssert.assertNear(2.0 / 3.0, jips.value(), 1e-12, "joint ips exact");
    }

    private static void testPropensityModel() {
        double[][] ctx = {{-2, 0}, {-1.5, 0}, {1.5, 0}, {2, 0}};
        int[] actions = {0, 0, 1, 1};
        PropensityModel model = new PropensityModel(2, 2, 0.01);
        double lossBefore = model.crossEntropyLoss(ctx, actions);
        model.fit(ctx, actions, 0.5, 80);
        double lossAfter = model.crossEntropyLoss(ctx, actions);
        TestAssert.assertTrue(lossAfter < lossBefore, "propensity loss decreases");
        TestAssert.assertTrue(model.propensity(new double[]{2, 0}, 1, 1e-4) > 0.7, "action 1 probable");
    }

    private static void testOverlapDiagnostics() {
        double[] lp = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
        double[] tp = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
        OverlapDiagnostics.OverlapReport report = OverlapDiagnostics.analyze(lp, tp);
        TestAssert.assertTrue(report.healthy(), "uniform overlap healthy");
        TestAssert.assertNear(1.0, report.essFraction(), 1e-12, "essFraction=1");
        double[][] curve = OverlapDiagnostics.clippingCurve(
                new double[]{1, 2, 5, 10}, new double[]{1, 0, 1, 1}, new double[]{1, 5, 10});
        TestAssert.assertEquals(3, curve.length, "clipping curve rows");
    }

    private static void testSensitivityAnalysis() {
        double[] lp = {0.5, 0.4, 0.6, 0.5};
        double[] tp = {0.5, 0.5, 0.5, 0.5};
        double[] r = {1.0, 1.0, 1.0, 1.0};
        SensitivityAnalysis.SensitivityBound b1 = SensitivityAnalysis.msmBounds(lp, tp, r, 1.0);
        TestAssert.assertNear(b1.nominalEstimate(), b1.lowerBound(), 1e-12, "gamma=1 lower=nominal");
        TestAssert.assertNear(b1.nominalEstimate(), b1.upperBound(), 1e-12, "gamma=1 upper=nominal");
        SensitivityAnalysis.SensitivityBound b2 = SensitivityAnalysis.msmBounds(lp, tp, r, 2.0);
        TestAssert.assertTrue(b2.lowerBound() < b1.lowerBound(), "wider lower at gamma=2");
        TestAssert.assertTrue(b2.upperBound() > b1.upperBound(), "wider upper at gamma=2");
        double gammaStar = SensitivityAnalysis.breakdownGamma(lp, tp, r, 0.75, 5.0);
        TestAssert.assertInRange(gammaStar, 1.0, 5.0, "breakdown gamma in range");
    }

    private static void testVarianceDecomposition() {
        double[] w = {1.0, 1.0, 1.0, 1.0};
        double[] r = {0.0, 1.0, 0.0, 1.0};
        double[] ql = {0.0, 1.0, 0.0, 1.0};
        double[] qt = {0.5, 0.5, 0.5, 0.5};
        VarianceDecomposition.DecompositionReport dec = VarianceDecomposition.analyzeDr(w, r, ql, qt);
        TestAssert.assertNear(0.0, dec.residualVariance(), 1e-12, "perfect qModel zero residual var");
        double[] bvm = VarianceDecomposition.biasVarianceMse(new double[]{1.0, 3.0}, 1.0);
        TestAssert.assertNear(1.0, bvm[0], 1e-12, "bias");
        TestAssert.assertNear(2.0, bvm[1], 1e-12, "sample variance");
        TestAssert.assertNear(3.0, bvm[2], 1e-12, "mse = bias^2 + var");
    }

    private static void testCounterfactualReplay() {
        List<LoggedRow> rows = List.of(
                new LoggedRow("a1", "r1", "p1", 0.5, 0.5, 1.0, 1.0, 2.0),
                new LoggedRow("a2", "r2", "p2", 0.5, 0.5, 0.0, 2.0, 3.0),
                new LoggedRow("a3", "r3", "p1", 0.5, 0.5, 1.0, 3.0, 4.0));
        CounterfactualReplay.ReplayResult res = CounterfactualReplay.replay(rows, row -> "p1");
        TestAssert.assertEquals(2, res.matchedCount(), "matched p1");
        TestAssert.assertNear(1.0, res.estimatedReward(), 1e-12, "replay reward=1");
        CounterfactualReplay.ReplayResult ipw = CounterfactualReplay.inversePropensityReplay(rows, row -> "p1", 10.0);
        TestAssert.assertNear(1.0, ipw.estimatedReward(), 1e-12, "ipw replay reward=1");
    }

    private static void testColumnarTable() {
        ColumnarTable table = new ColumnarTable(
                Map.of("reward", new double[]{1.0, 0.0, 1.0, 0.5}),
                Map.of("policy", new String[]{"a", "a", "b", "b"}));
        TestAssert.assertEquals(4, table.rowCount(), "rowCount");
        TestAssert.assertEquals(2, table.filterByString("policy", "a").rowCount(), "filter policy");
        TestAssert.assertEquals(2, table.groupBy("policy").size(), "groupBy size");
        TestAssert.assertNear(0.0, table.sortByNumeric("reward", true).numericColumn("reward")[0], 1e-12, "sort asc");
        TestAssert.assertTrue(table.toCsv().contains("policy,reward"), "csv header");
    }

    private static void testConfigLoader() {
        ConfigLoader cfg = ConfigLoader.parseProperties("# comment\nseed = 42\nclip = 0.05\nverbose = true\n");
        TestAssert.assertEquals(42, cfg.getInt("seed", 0), "cfg int");
        TestAssert.assertNear(0.05, cfg.getDouble("clip", 0.1), 1e-12, "cfg double");
        TestAssert.assertTrue(cfg.getBoolean("verbose", false), "cfg boolean");
        ConfigLoader cli = ConfigLoader.parseCliArgs(new String[]{"--seed=99", "--dry-run"});
        ConfigLoader merged = cfg.mergeWith(cli);
        TestAssert.assertEquals(99, merged.getInt("seed", 0), "merged override");
        TestAssert.assertTrue(merged.getBoolean("dry-run", false), "flag bool");
    }

    private static void testAuditLogStore() {
        AuditLogStore store = new AuditLogStore();
        store.append("gate", "{\"verdict\":\"PASS\"}");
        store.append("eval", "{\"ips\":0.62}");
        TestAssert.assertEquals(2, store.size(), "audit size");
        TestAssert.assertTrue(store.verifyChain(), "hash chain intact");
        TestAssert.assertEquals(1, store.filterByType("gate").size(), "filter gate");
        TestAssert.assertTrue(store.toJsonLines().contains("PASS"), "jsonl export");
    }

    private static void testEventBus() {
        DiagnosticEventBus bus = new DiagnosticEventBus();
        AtomicInteger seen = new AtomicInteger(0);
        bus.subscribe("ope", e -> seen.incrementAndGet());
        bus.subscribe("*", e -> seen.incrementAndGet());
        bus.publish("ope", "gate checked", Map.of("ess", 120.0));
        bus.publish("sim", "step done", Map.of("reward", 1.0));
        TestAssert.assertEquals(3, seen.get(), "exact + wildcard notifications");
        TestAssert.assertEquals(2, bus.history().size(), "history size");
    }
}
