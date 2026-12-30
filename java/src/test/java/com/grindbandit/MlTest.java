package com.grindbandit;

import com.grindbandit.ml.ClusterEvaluator;
import com.grindbandit.ml.ElasticNetModel;
import com.grindbandit.ml.GradientBoostedClassifier;
import com.grindbandit.ml.IsolationForest;
import com.grindbandit.ml.IsotonicRegressor;
import com.grindbandit.ml.MultilayerPerceptron;

import java.util.Random;

/**
 * Unit tests for com.grindbandit.ml models and evaluators.
 */
public final class MlTest {

    public static void runAll() {
        testMultilayerPerceptron();
        testElasticNet();
        testGradientBoostedClassifier();
        testIsotonicRegressor();
        testClusterEvaluator();
        testIsolationForest();
    }

    private static void testMultilayerPerceptron() {
        double[][] X = {{0.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {1.0, 0.0}};
        double[] y = {0.0, 1.0, 1.0, 1.0};
        MultilayerPerceptron mlp = new MultilayerPerceptron(2, 8, true, 42L);
        mlp.fit(X, y, 300, 0.2, 0.001);
        TestAssert.assertTrue(mlp.predict(new double[]{1.0, 1.0}) > 0.7, "MLP predicts positive class");
        TestAssert.assertTrue(mlp.predict(new double[]{0.0, 0.0}) < 0.5, "MLP predicts negative class");
    }

    private static void testElasticNet() {
        int n = 40;
        double[][] X = new double[n][2];
        double[] y = new double[n];
        Random rng = new Random(7L);
        for (int i = 0; i < n; i++) {
            X[i][0] = rng.nextGaussian();
            X[i][1] = rng.nextGaussian();
            y[i] = 2.0 + 3.0 * X[i][0];
        }
        ElasticNetModel en = new ElasticNetModel(0.05, 0.5, 500, 1e-6);
        en.fit(X, y);
        TestAssert.assertNear(3.0, en.getWeights()[0], 0.3, "Recovers informative weight");
        TestAssert.assertTrue(Math.abs(en.getWeights()[1]) < 0.3, "Shrinks irrelevant weight");
    }

    private static void testGradientBoostedClassifier() {
        double[][] X = {{-2.0}, {-1.5}, {-1.0}, {1.0}, {1.5}, {2.0}};
        int[] y = {0, 0, 0, 1, 1, 1};
        GradientBoostedClassifier gbc = new GradientBoostedClassifier(15, 0.3);
        gbc.fit(X, y);
        TestAssert.assertEquals(0, gbc.predictLabel(new double[]{-1.8}, 0.5), "Class 0 prediction");
        TestAssert.assertEquals(1, gbc.predictLabel(new double[]{1.8}, 0.5), "Class 1 prediction");
        double[] imp = gbc.featureImportances(1);
        TestAssert.assertNear(1.0, imp[0], 1e-12, "Single feature importance = 1");
    }

    private static void testIsotonicRegressor() {
        double[] x = {0.0, 1.0, 2.0, 3.0, 4.0};
        double[] y = {0.1, 0.4, 0.3, 0.8, 0.9};
        IsotonicRegressor iso = new IsotonicRegressor(true);
        iso.fit(x, y);
        double prev = Double.NEGATIVE_INFINITY;
        for (double xi : x) {
            double pred = iso.predict(xi);
            TestAssert.assertTrue(pred + 1e-12 >= prev, "Isotonic predictions are non-decreasing");
            prev = pred;
        }
        TestAssert.assertNear(0.35, iso.predict(1.5), 1e-12, "Violators pooled to mean");
    }

    private static void testClusterEvaluator() {
        double[][] X = {{0.0, 0.0}, {0.1, 0.0}, {10.0, 10.0}, {10.1, 10.0}};
        int[] labels = {0, 0, 1, 1};
        double[][] centroids = {{0.05, 0.0}, {10.05, 10.0}};
        double sil = ClusterEvaluator.silhouetteScore(X, labels);
        TestAssert.assertTrue(sil > 0.95, "Well-separated clusters have high silhouette");
        TestAssert.assertTrue(ClusterEvaluator.inertia(X, labels, centroids) < 0.05, "Low inertia");
    }

    private static void testIsolationForest() {
        double[][] X = new double[40][2];
        Random rng = new Random(11L);
        for (int i = 0; i < 40; i++) {
            X[i][0] = rng.nextGaussian() * 0.5;
            X[i][1] = rng.nextGaussian() * 0.5;
        }
        IsolationForest forest = new IsolationForest(40, 24, 42L);
        forest.fit(X);
        double normalScore = forest.anomalyScore(new double[]{0.0, 0.0});
        double outlierScore = forest.anomalyScore(new double[]{10.0, 10.0});
        TestAssert.assertTrue(outlierScore > normalScore, "Outlier gets higher anomaly score");
    }
}
