package com.grindbandit;

import com.grindbandit.calibration.ReliabilityBin;
import com.grindbandit.simulation.CurriculumGraph;
import com.grindbandit.simulation.DelayedFeedbackSimulator;
import com.grindbandit.simulation.ForgettingCurveSimulator;
import com.grindbandit.simulation.LearnerKnowledgeModel;
import com.grindbandit.storage.BinaryCodec;
import com.grindbandit.storage.CliArgumentParser;
import com.grindbandit.storage.MetricsTableBuilder;
import com.grindbandit.storage.SvgDiagnosticCharts;
import java.util.List;
import java.util.Map;

/**
 * Tests for simulation models and storage/reporting utilities.
 */
public final class SimulationStorageTest {

    private SimulationStorageTest() {
    }

    public static void runAll() {
        testCurriculumGraph();
        testForgettingAndKnowledge();
        testDelayedFeedback();
        testBinaryCodec();
        testTableAndCharts();
        testCliParser();
    }

    private static void testCurriculumGraph() {
        CurriculumGraph g = new CurriculumGraph()
                .addPrerequisite("arrays", "two_pointers")
                .addPrerequisite("arrays", "prefix_sum")
                .addPrerequisite("two_pointers", "sliding_window");
        List<String> topo = g.topologicalOrder();
        TestAssert.assertEquals("arrays", topo.get(0), "arrays first in topo order");
        List<String> frontier0 = g.unlockedFrontier(Map.of(), 0.7);
        TestAssert.assertEquals(List.of("arrays"), frontier0, "only arrays unlocked initially");
        List<String> frontier1 = g.unlockedFrontier(Map.of("arrays", 0.8), 0.7);
        TestAssert.assertEquals(2, frontier1.size(), "two_pointers and prefix_sum unlocked");
    }

    private static void testForgettingAndKnowledge() {
        TestAssert.assertNear(1.0, ForgettingCurveSimulator.exponentialRetention(0.0, 10.0), 1e-12, "exp(0)=1");
        TestAssert.assertNear(0.5, ForgettingCurveSimulator.halfLifeRetention(5.0, 5.0), 1e-12, "hlr at 1 half-life");
        ForgettingCurveSimulator.Sm2State s0 = new ForgettingCurveSimulator.Sm2State(0, 2.5, 0);
        ForgettingCurveSimulator.Sm2State s1 = ForgettingCurveSimulator.updateSm2(s0, 5);
        ForgettingCurveSimulator.Sm2State s2 = ForgettingCurveSimulator.updateSm2(s1, 4);
        TestAssert.assertEquals(1, s1.intervalDays(), "sm2 rep1 interval 1");
        TestAssert.assertEquals(6, s2.intervalDays(), "sm2 rep2 interval 6");

        LearnerKnowledgeModel.BktParams bkt = new LearnerKnowledgeModel.BktParams(0.2, 0.15, 0.2, 0.1);
        double pUp = LearnerKnowledgeModel.bktUpdatePosterior(0.2, true, bkt);
        double pDown = LearnerKnowledgeModel.bktUpdatePosterior(0.2, false, bkt);
        TestAssert.assertTrue(pUp > pDown, "correct answer raises mastery posterior");
        TestAssert.assertNear(0.5, LearnerKnowledgeModel.irt1Pl(1.0, 1.0), 1e-12, "1PL at theta=b is 0.5");
        TestAssert.assertTrue(LearnerKnowledgeModel.fisherInformation2Pl(1.0, 1.0, 1.5) > 0.5, "peak Fisher info");
    }

    private static void testDelayedFeedback() {
        DelayedFeedbackSimulator sim = new DelayedFeedbackSimulator(10);
        sim.schedule("a", 0, 0, 3, 1.0);
        sim.schedule("b", 1, 0, 7, 0.0);
        sim.schedule("c", 2, 0, 20, 1.0); // censored
        TestAssert.assertEquals(1L, sim.censoredCount(), "1 censored event");
        TestAssert.assertEquals(1, sim.pollArrived(5).size(), "1 event arrived by t=5");
        TestAssert.assertEquals(1, sim.pollArrived(10).size(), "1 event arrived by t=10");
        TestAssert.assertEquals(2L, sim.deliveredCount(), "2 total delivered");
    }

    private static void testBinaryCodec() {
        double[] v = {1.5, -2.25, 0.0, Math.PI};
        byte[] vb = BinaryCodec.encodeVector(v);
        TestAssert.assertArrayNear(v, BinaryCodec.decodeVector(vb), 0.0, "vector codec exact");

        double[][] m = {{1.0, 2.0}, {3.0, 4.0}};
        byte[] mb = BinaryCodec.encodeMatrix(m);
        double[][] dec = BinaryCodec.decodeMatrix(mb);
        TestAssert.assertArrayNear(m[0], dec[0], 0.0, "matrix row 0 exact");
        TestAssert.assertArrayNear(m[1], dec[1], 0.0, "matrix row 1 exact");
    }

    private static void testTableAndCharts() {
        MetricsTableBuilder tbl = new MetricsTableBuilder("Policy", "IPS", "ESS")
                .addRow("linucb", "0.71", "180.2")
                .addRow("lints", "0.76", "210.5");
        TestAssert.assertTrue(tbl.toMarkdown().contains("| linucb | 0.71 | 180.2 |"), "markdown row");
        TestAssert.assertTrue(tbl.toLatex().contains("\\begin{tabular}"), "latex header");
        TestAssert.assertTrue(tbl.toCsv().contains("Policy,IPS,ESS"), "csv header");
        TestAssert.assertTrue(tbl.toPlainText().contains("lints"), "plain text row");

        String svg = SvgDiagnosticCharts.reliabilityDiagram(
                List.of(new ReliabilityBin(0, 0.0, 0.5, 10, 0.25, 0.3, 0.05),
                        new ReliabilityBin(1, 0.5, 1.0, 10, 0.75, 0.7, 0.05)),
                "Reliability", 400, 300);
        TestAssert.assertTrue(svg.startsWith("<svg"), "valid svg start");
        String forest = SvgDiagnosticCharts.forestPlot(
                new String[]{"IPS", "DR"}, new double[]{0.6, 0.65},
                new double[]{0.5, 0.58}, new double[]{0.7, 0.72}, "OPE", 500);
        TestAssert.assertTrue(forest.contains("</svg>"), "valid forest svg");
    }

    private static void testCliParser() {
        CliArgumentParser p = CliArgumentParser.parse(
                new String[]{"evaluate", "--seed=42", "--bins", "10", "--dry-run=true", "input.csv"});
        TestAssert.assertEquals("evaluate", p.command(), "subcommand");
        TestAssert.assertEquals(42L, p.longOption("seed", 0L), "seed option");
        TestAssert.assertEquals(10, p.intOption("bins", 0), "bins option");
        TestAssert.assertTrue(p.hasFlag("dry-run"), "flag");
        TestAssert.assertEquals(List.of("input.csv"), p.positionals(), "positional");
    }
}
