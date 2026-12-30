package com.grindbandit;

import com.grindbandit.features.FeatureDriftMonitor;
import com.grindbandit.features.FeatureEncoder;
import com.grindbandit.features.FeatureImportance;
import com.grindbandit.features.FeatureScaler;
import com.grindbandit.features.PolynomialFeatures;
import com.grindbandit.features.SchemaValidator;
import java.util.List;
import java.util.Map;

/**
 * Unit tests for com.grindbandit.features.
 */
public final class FeaturesTest {

    private FeaturesTest() {
    }

    public static void runAll() {
        testScalers();
        testEncoders();
        testPolynomialFeatures();
        testDriftMonitor();
        testImportance();
        testSchemaValidator();
    }

    private static void testScalers() {
        double[][] x = {{1.0, 10.0}, {2.0, 20.0}, {3.0, 30.0}, {4.0, 40.0}};
        for (FeatureScaler.Mode m : FeatureScaler.Mode.values()) {
            FeatureScaler s = new FeatureScaler(m);
            double[][] z = s.fitTransform(x);
            for (int r = 0; r < x.length; r++) {
                double[] rt = s.inverseTransformRow(z[r]);
                TestAssert.assertArrayNear(x[r], rt, 1e-10, "scaler roundtrip " + m);
            }
        }
        TestAssert.assertThrows(IllegalStateException.class,
                () -> new FeatureScaler(FeatureScaler.Mode.STANDARD).transformRow(new double[]{1.0}),
                "unfitted throws");
    }

    private static void testEncoders() {
        List<String> cats = List.of("dp", "graph", "dp", "tree");
        FeatureEncoder.OneHotEncoder ohe = new FeatureEncoder.OneHotEncoder().fit(cats);
        TestAssert.assertEquals(3, ohe.vocabulary().size(), "ohe vocab size");
        TestAssert.assertArrayNear(new double[]{1, 0, 0}, ohe.transformValue("dp"), 1e-12, "ohe dp");
        TestAssert.assertArrayNear(new double[]{0, 0, 0}, ohe.transformValue("unknown"), 1e-12, "ohe unseen");

        FeatureEncoder.TargetEncoder te = new FeatureEncoder.TargetEncoder(1.0)
                .fit(cats, new double[]{1.0, 0.0, 1.0, 0.0});
        TestAssert.assertTrue(te.transformValue("dp") > te.transformValue("graph"), "te ordering");
        TestAssert.assertNear(0.5, te.transformValue("unseen"), 1e-12, "te unseen fallback");

        double[] h1 = FeatureEncoder.hashEncode(List.of("dp", "medium"), 16);
        double[] h2 = FeatureEncoder.hashEncode(List.of("dp", "medium"), 16);
        TestAssert.assertArrayNear(h1, h2, 0.0, "hashEncode deterministic");

        Map<String, Double> freq = FeatureEncoder.frequencyEncode(cats);
        TestAssert.assertNear(0.5, freq.get("dp"), 1e-12, "freq dp");
    }

    private static void testPolynomialFeatures() {
        PolynomialFeatures pf = new PolynomialFeatures(true, false);
        double[] row = {2.0, 3.0};
        double[] expanded = pf.transformRow(row);
        TestAssert.assertEquals(6, expanded.length, "poly dim");
        TestAssert.assertArrayNear(new double[]{1, 2, 3, 4, 9, 6}, expanded, 1e-12, "poly values");
        TestAssert.assertEquals(6, pf.featureNames(List.of("a", "b")).size(), "poly names");

        PolynomialFeatures inter = new PolynomialFeatures(false, true);
        TestAssert.assertArrayNear(new double[]{2, 3, 6}, inter.transformRow(row), 1e-12, "interaction only");
    }

    private static void testDriftMonitor() {
        double[][] ref = new double[40][2];
        double[][] shifted = new double[40][2];
        for (int i = 0; i < 40; i++) {
            ref[i][0] = i * 0.1;
            ref[i][1] = (i % 5) * 0.2;
            shifted[i][0] = i * 0.1 + 5.0; // strong drift
            shifted[i][1] = (i % 5) * 0.2; // identical
        }
        FeatureDriftMonitor monitor = new FeatureDriftMonitor(5);
        List<FeatureDriftMonitor.ColumnDrift> report = monitor.compare(ref, shifted, List.of("f0", "f1"));
        TestAssert.assertEquals(FeatureDriftMonitor.Severity.HIGH, report.get(0).severity(), "f0 high drift");
        TestAssert.assertEquals(FeatureDriftMonitor.Severity.STABLE, report.get(1).severity(), "f1 stable");
    }

    private static void testImportance() {
        double[][] x = {{1, 0, 5}, {2, 0, 4}, {3, 0, 3}, {4, 0, 2}};
        double[] y = {2, 4, 6, 8};
        List<FeatureImportance.ImportanceEntry> univ = FeatureImportance.univariateCorrelation(
                x, y, List.of("signal", "const", "anti"));
        TestAssert.assertNear(1.0, univ.get(0).score(), 1e-12, "top univ corr");

        List<FeatureImportance.ImportanceEntry> lin = FeatureImportance.fromLinearWeights(
                new double[]{0.2, 0.8}, List.of("a", "b"));
        TestAssert.assertEquals("b", lin.get(0).featureName(), "linear top weight");
        TestAssert.assertNear(0.8, lin.get(0).normalizedShare(), 1e-12, "linear share");
    }

    private static void testSchemaValidator() {
        SchemaValidator validator = new SchemaValidator(List.of(
                new SchemaValidator.ColumnRule("p", 0.0, 1.0, false),
                new SchemaValidator.ColumnRule("x", -10.0, 10.0, true)));
        double[][] ok = {{0.2, 1.0}, {0.8, 1.0}};
        TestAssert.assertTrue(validator.validate(ok).valid(), "valid matrix");
        double[][] bad = {{1.5, Double.NaN}, {1.5, 0.0}};
        SchemaValidator.ValidationReport report = validator.validate(bad);
        TestAssert.assertFalse(report.valid(), "invalid matrix flagged");
        TestAssert.assertTrue(report.violations().size() >= 3, "multiple violations reported");
    }
}
