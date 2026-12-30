package com.grindbandit;

import com.grindbandit.data.prep.FeatureCrossBuilder;
import com.grindbandit.data.prep.MinMaxScaler;
import com.grindbandit.data.prep.OneHotEncoder;
import com.grindbandit.data.prep.OutlierClipper;
import com.grindbandit.data.prep.StandardScaler;
import com.grindbandit.reporting.ext.ExecutiveReportBuilder;
import com.grindbandit.reporting.ext.ExperimentComparisonTable;
import com.grindbandit.reporting.ext.PolicyAuditHtmlReport;
import com.grindbandit.sim.synthetic.ContextualRewardGenerator;
import com.grindbandit.sim.synthetic.DelayedLogGenerator;
import com.grindbandit.sim.synthetic.LogDatasetGenerator;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Unit tests for data preparation, synthetic dataset generation, and reporting helpers.
 */
public final class Wave5DataPrepReportTest {

    private Wave5DataPrepReportTest() {}

    public static void runAll() {
        testScalers();
        testOutlierClipper();
        testOneHotAndCross();
        testSyntheticGenerators();
        testReporting();
    }

    private static void testScalers() {
        double[][] raw = {{1.0, 10.0}, {2.0, 20.0}, {3.0, 30.0}};
        StandardScaler ss = new StandardScaler();
        double[][] scaled = ss.fitTransform(raw);
        TestAssert.assertNear(0.0, scaled[1][0], 1e-12, "Centered middle value");
        double[][] inv = ss.inverseTransform(scaled);
        TestAssert.assertNear(30.0, inv[2][1], 1e-12, "Exact inverse transform");

        MinMaxScaler mm = new MinMaxScaler(-1.0, 1.0);
        double[][] mmOut = mm.fitTransform(raw);
        TestAssert.assertNear(-1.0, mmOut[0][0], 1e-12, "Min maps to -1");
        TestAssert.assertNear(1.0, mmOut[2][1], 1e-12, "Max maps to +1");
    }

    private static void testOutlierClipper() {
        double[] data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 100};
        double[] win = OutlierClipper.winsorize(data, 0.1, 0.9);
        TestAssert.assertTrue(win[9] < 100.0, "Upper outlier clipped");
        double[] iqr = OutlierClipper.clipIqr(data, 1.5);
        TestAssert.assertTrue(iqr[9] < 20.0, "IQR fence caps extreme outlier");
    }

    private static void testOneHotAndCross() {
        OneHotEncoder enc = new OneHotEncoder().fit(new String[]{"easy", "med", "hard"});
        TestAssert.assertEquals(3, enc.cardinality(), "Cardinality = 3");
        double[] v = enc.encode("med");
        TestAssert.assertNear(1.0, v[1], 1e-12, "One-hot index 1 set");
        double[] unk = enc.encode("unknown");
        TestAssert.assertNear(0.0, unk[0] + unk[1] + unk[2], 1e-12, "Unseen encodes to zero");

        FeatureCrossBuilder fcb = new FeatureCrossBuilder(true, true);
        TestAssert.assertEquals(6, fcb.outputDimension(2), "bias + 2 + 2 + 1 = 6");
        double[] cross = fcb.transform(new double[]{2.0, 3.0});
        TestAssert.assertNear(6.0, cross[5], 1e-12, "Cross term 2*3 = 6");
    }

    private static void testSyntheticGenerators() {
        ContextualRewardGenerator gen = new ContextualRewardGenerator(
                ContextualRewardGenerator.Surface.QUADRATIC, 3, 2, 19L);
        double r = gen.sampleBinary(new double[]{0.5, -0.5}, 1);
        TestAssert.assertTrue(r == 0.0 || r == 1.0, "Binary sample valid");

        LogDatasetGenerator.Dataset ds = LogDatasetGenerator.generate(100, 3, 2, 0.3, 0.1, 42L);
        TestAssert.assertEquals(100, ds.actions.length, "100 actions generated");
        TestAssert.assertInRange(ds.trueTargetValue, 0.0, 1.0, "True target value in [0,1]");

        DelayedLogGenerator.LogRow[] rows = DelayedLogGenerator.generate(50, new double[]{0.2, 0.5}, 5.0, 7L);
        TestAssert.assertEquals(50, rows.length, "50 delayed rows generated");
    }

    private static void testReporting() {
        ExecutiveReportBuilder rb = new ExecutiveReportBuilder("Weekly Summary")
                .addKpi("SNIPS", 0.72, "%.2f")
                .addFinding("Candidate outperforms baseline")
                .addAction("Promote policy to 10% shadow traffic");
        String md = rb.buildMarkdown();
        TestAssert.assertTrue(md.contains("Weekly Summary"), "Title included");
        TestAssert.assertTrue(md.contains("0.72"), "KPI formatted");

        ExperimentComparisonTable tbl = new ExperimentComparisonTable()
                .add("baseline", 0.5, 0.51, 0.52, 95.0)
                .add("linucb", 0.65, 0.64, 0.68, 88.0);
        TestAssert.assertTrue(tbl.toMarkdown().indexOf("linucb") < tbl.toMarkdown().indexOf("baseline"), "Sorted by DR desc");
        TestAssert.assertTrue(tbl.toCsv().contains("policy,ips,snips,dr,ess"), "CSV header present");

        Map<String, Double> metrics = new LinkedHashMap<>();
        metrics.put("Kish ESS", 88.0);
        String html = PolicyAuditHtmlReport.render("LinUCB", true, metrics);
        TestAssert.assertTrue(html.contains("PASS"), "HTML badge PASS");
    }
}
