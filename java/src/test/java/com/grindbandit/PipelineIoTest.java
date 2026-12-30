package com.grindbandit;

import com.grindbandit.io.pipeline.CsvTableReader;
import com.grindbandit.io.pipeline.DataQualityProfiler;
import com.grindbandit.io.pipeline.ExperimentDiffTool;
import com.grindbandit.io.pipeline.JsonlEventStore;
import com.grindbandit.io.pipeline.ReportManifestBuilder;

import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Unit tests for com.grindbandit.io.pipeline classes.
 */
public final class PipelineIoTest {

    public static void runAll() {
        testCsvTableReader();
        testJsonlEventStore();
        testDataQualityProfiler();
        testExperimentDiffTool();
        testReportManifestBuilder();
    }

    private static void testCsvTableReader() {
        String csv = "id,name,score\n1,\"alpha, beta\",0.75\n2,\"quoted \"\"x\"\"\",0.50\n";
        CsvTableReader.Table t = CsvTableReader.parse(csv);
        TestAssert.assertEquals(2, t.rowCount(), "Two CSV rows");
        TestAssert.assertEquals(3, t.columnCount(), "Three CSV cols");
        TestAssert.assertEquals("alpha, beta", t.get(0, "name"), "Comma inside quotes");
        TestAssert.assertEquals("quoted \"x\"", t.get(1, "name"), "Escaped quotes");
        double[] scores = t.getDoubleColumn("score");
        TestAssert.assertNear(0.75, scores[0], 1e-12, "Double parse row 0");
        TestAssert.assertNear(0.50, scores[1], 1e-12, "Double parse row 1");
        String roundTrip = CsvTableReader.formatTable(t, ',');
        TestAssert.assertEquals(2, CsvTableReader.parse(roundTrip).rowCount(), "Round-trip row count");
    }

    private static void testJsonlEventStore() {
        JsonlEventStore store = new JsonlEventStore();
        store.append(100L, "reward", Map.of("arm", 1, "value", 0.9));
        store.append(200L, "reward", Map.of("arm", 2, "value", 0.3));
        store.append(300L, "exposure", Map.of("arm", 1));
        TestAssert.assertEquals(3, store.size(), "3 events stored");
        TestAssert.assertEquals(2, store.filterByType("reward").size(), "Filter by type");
        TestAssert.assertEquals(2, store.filterByTimeRange(150L, 350L).size(), "Filter by time range");
        TestAssert.assertEquals(1, store.tail(1).size(), "Tail limit");
        String jsonl = store.exportJsonl();
        TestAssert.assertEquals(3, jsonl.strip().split("\n").length, "3 JSONL lines");
    }

    private static void testDataQualityProfiler() {
        double[] vals = {1.0, 2.0, 3.0, 4.0, Double.NaN, 0.0, -1.0};
        DataQualityProfiler.NumericProfile np = DataQualityProfiler.profileNumeric("x", vals);
        TestAssert.assertEquals(1, np.missingCount, "One missing value");
        TestAssert.assertEquals(1, np.zeroCount, "One zero value");
        TestAssert.assertEquals(1, np.negativeCount, "One negative value");
        TestAssert.assertNear(-1.0, np.min, 1e-12, "Min value");
        TestAssert.assertNear(4.0, np.max, 1e-12, "Max value");

        String[] cats = {"a", "b", "a", "", "a"};
        DataQualityProfiler.CategoricalProfile cp = DataQualityProfiler.profileCategorical("c", cats);
        TestAssert.assertEquals(1, cp.missingCount, "One missing cat");
        TestAssert.assertEquals(2, cp.uniqueCount, "Two unique cats");
        TestAssert.assertEquals("a", cp.topValue, "Top category");
        TestAssert.assertEquals(3, cp.topCount, "Top count");

        List<String> issues = DataQualityProfiler.detectIssues(np, 0.05);
        TestAssert.assertFalse(issues.isEmpty(), "Missing threshold issue flagged");
    }

    private static void testExperimentDiffTool() {
        Map<String, Double> base = Map.of("reward", 0.50, "ece", 0.04, "old_metric", 1.0);
        Map<String, Double> cand = Map.of("reward", 0.55, "ece", 0.06, "new_metric", 2.0);
        ExperimentDiffTool.DiffReport diff = ExperimentDiffTool.compare(base, cand, Set.of("ece"), 1e-6);
        TestAssert.assertTrue(diff.hasRegressions(), "ECE increase is regression");
        TestAssert.assertEquals(1, diff.improvementCount, "One improvement");
        TestAssert.assertEquals(1, diff.regressionCount, "One regression");
        TestAssert.assertTrue(diff.toMarkdown().contains("REGRESSED"), "Markdown shows regression");
    }

    private static void testReportManifestBuilder() {
        String json = new ReportManifestBuilder("run-001", 42L)
                .addTag("policy", "linucb")
                .addTextArtifact("metrics", "metrics.json", "application/json", "{\"ok\":true}")
                .toJson();
        TestAssert.assertTrue(json.contains("\"run_id\": \"run-001\""), "Contains run_id");
        TestAssert.assertTrue(json.contains("\"seed\": 42"), "Contains seed");
        TestAssert.assertTrue(json.contains("\"sha256\":"), "Contains sha256 digest");
        TestAssert.assertEquals(64, ReportManifestBuilder.sha256("abc".getBytes()).length(), "SHA-256 hex length");
    }
}
