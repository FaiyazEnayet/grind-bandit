package com.grindbandit;

import com.grindbandit.io.formats.ColumnarTableWriter;
import com.grindbandit.io.formats.JsonCompactParser;
import com.grindbandit.io.formats.PropertiesConfig;
import com.grindbandit.io.formats.TsvCodec;
import com.grindbandit.policies.wrappers.EpsilonFloorWrapper;
import com.grindbandit.policies.wrappers.PolicyEnsembleVoter;
import com.grindbandit.policies.wrappers.RoundRobinWarmup;
import com.grindbandit.policies.wrappers.ShadowPolicyLogger;
import com.grindbandit.policies.wrappers.SoftmaxTuner;
import java.util.List;
import java.util.Map;

/**
 * Unit tests for Wave 4 policy wrappers and lightweight I/O formatters/parsers.
 */
public final class Wave4PolicyIoTest {

    private Wave4PolicyIoTest() {}

    public static void runAll() {
        testEpsilonFloor();
        testSoftmaxTuner();
        testRoundRobinWarmup();
        testShadowLogger();
        testEnsembleVoter();
        testColumnarWriter();
        testTsvCodec();
        testJsonParser();
        testPropertiesConfig();
    }

    private static void testEpsilonFloor() {
        EpsilonFloorWrapper wrap = new EpsilonFloorWrapper(0.1);
        double[] out = wrap.apply(new double[]{1.0, 0.0, 0.0});
        double sum = 0.0;
        for (double p : out) {
            TestAssert.assertTrue(p >= 0.1 - 1e-12, "Floor enforced");
            sum += p;
        }
        TestAssert.assertNear(1.0, sum, 1e-12, "Sums to 1");
    }

    private static void testSoftmaxTuner() {
        double[] scores = {0.0, 1.0, 2.0};
        double targetH = 0.8;
        double temp = SoftmaxTuner.tuneTemperatureForEntropy(scores, targetH);
        double actualH = SoftmaxTuner.entropy(SoftmaxTuner.softmax(scores, temp));
        TestAssert.assertNear(targetH, actualH, 1e-4, "Entropy target matched");
    }

    private static void testRoundRobinWarmup() {
        RoundRobinWarmup rr = new RoundRobinWarmup(3, 2);
        TestAssert.assertFalse(rr.isWarmupComplete(), "Not complete initially");
        int[] seq = new int[6];
        for (int i = 0; i < 6; i++) seq[i] = rr.nextWarmupAction();
        TestAssert.assertEquals(0, seq[0], "Arm 0 first");
        TestAssert.assertEquals(1, seq[1], "Arm 1 second");
        TestAssert.assertEquals(2, seq[2], "Arm 2 third");
        TestAssert.assertTrue(rr.isWarmupComplete(), "Complete after 6 pulls");
    }

    private static void testShadowLogger() {
        ShadowPolicyLogger logger = new ShadowPolicyLogger();
        logger.log(0, new double[]{0.8, 0.2}, 0, new double[]{0.8, 0.2});
        logger.log(0, new double[]{0.5, 0.5}, 1, new double[]{0.2, 0.8});
        TestAssert.assertNear(0.5, logger.disagreementRate(), 1e-12, "Disagreement rate 0.5");
        TestAssert.assertNear(0.15, logger.meanTvDistance(), 1e-12, "Mean TV distance 0.15");
        TestAssert.assertNear(1.0, logger.maxImportanceRatio(), 1e-12, "Max ratio 1.0");
    }

    private static void testEnsembleVoter() {
        double[][] probs = {{0.8, 0.2}, {0.4, 0.6}};
        double[] lin = PolicyEnsembleVoter.linearPool(probs, new double[]{1.0, 1.0});
        TestAssert.assertNear(0.6, lin[0], 1e-12, "Linear pool arm 0");
        double[] geo = PolicyEnsembleVoter.geometricPool(probs, new double[]{1.0, 1.0});
        TestAssert.assertNear(1.0, geo[0] + geo[1], 1e-12, "Geometric pool sums to 1");
    }

    private static void testColumnarWriter() {
        ColumnarTableWriter w = new ColumnarTableWriter()
                .addStringColumn("policy", List.of("linucb", "eps"))
                .addColumn("reward", new double[]{0.75, 0.50}, 2);
        String csv = w.toDelimited(',');
        TestAssert.assertTrue(csv.contains("policy,reward"), "CSV header present");
        TestAssert.assertTrue(csv.contains("linucb,0.75"), "CSV row present");
        String md = w.toMarkdown();
        TestAssert.assertTrue(md.contains("| policy | reward |"), "Markdown header present");
    }

    private static void testTsvCodec() {
        List<String[]> rows = List.of(
                new String[]{"arm", "note"},
                new String[]{"a1", "tab\there\nline2"}
        );
        String enc = TsvCodec.encode(rows);
        List<String[]> dec = TsvCodec.decode(enc);
        TestAssert.assertEquals(2, dec.size(), "Two rows decoded");
        TestAssert.assertEquals("tab\there\nline2", dec.get(1)[1], "Special chars round-trip");
    }

    @SuppressWarnings("unchecked")
    private static void testJsonParser() {
        String json = "{\"name\":\"grind-bandit\",\"arms\":4,\"rates\":[0.2,0.8],\"ok\":true}";
        Map<String, Object> map = (Map<String, Object>) JsonCompactParser.parse(json);
        TestAssert.assertEquals("grind-bandit", map.get("name"), "JSON string parsed");
        TestAssert.assertNear(4.0, (Double) map.get("arms"), 1e-12, "JSON number parsed");
        TestAssert.assertEquals(Boolean.TRUE, map.get("ok"), "JSON boolean parsed");
    }

    private static void testPropertiesConfig() {
        PropertiesConfig cfg = PropertiesConfig.parse("# comment\nseed = 42\nlr = 0.05\nverbose = true\n");
        TestAssert.assertEquals(42, cfg.getInt("seed", 0), "Int parsed");
        TestAssert.assertNear(0.05, cfg.getDouble("lr", 0.0), 1e-12, "Double parsed");
        TestAssert.assertTrue(cfg.getBoolean("verbose", false), "Boolean parsed");
        TestAssert.assertTrue(cfg.format().contains("seed=42"), "Format preserves key");
    }
}
