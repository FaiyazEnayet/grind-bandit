package com.grindbandit;

import com.grindbandit.metrics.RegressionMetrics;
import com.grindbandit.models.DecisionStump;
import com.grindbandit.models.GradientBoostedRegressor;
import com.grindbandit.models.KernelRidgeModel;
import com.grindbandit.models.LassoRegressionModel;
import com.grindbandit.models.LogisticRegressionModel;
import com.grindbandit.models.OnlineSgdRegressor;
import com.grindbandit.models.RandomForestRegressor;
import com.grindbandit.models.RegressionTree;
import com.grindbandit.models.RidgeRegressionModel;

/**
 * Unit tests for all reward/outcome regression and classification models.
 */
public final class ModelsTest {

    private ModelsTest() {
    }

    public static void runAll() {
        testRidge();
        testLogistic();
        testLasso();
        testStumpAndTree();
        testRandomForestAndGbr();
        testKernelRidge();
        testOnlineSgd();
    }

    private static void testRidge() {
        double[][] x = {{0.0}, {1.0}, {2.0}, {3.0}, {4.0}};
        double[] y = {1.0, 3.0, 5.0, 7.0, 9.0};
        RidgeRegressionModel m = new RidgeRegressionModel(1e-6, true).fit(x, y);
        TestAssert.assertNear(2.0, m.weights()[0], 1e-4, "ridge slope");
        TestAssert.assertNear(1.0, m.intercept(), 1e-4, "ridge intercept");
        TestAssert.assertNear(11.0, m.predictRow(new double[]{5.0}), 1e-3, "ridge predict");
    }

    private static void testLogistic() {
        double[][] x = {{-3.0}, {-2.0}, {-1.0}, {1.0}, {2.0}, {3.0}};
        double[] y = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
        LogisticRegressionModel m = new LogisticRegressionModel(0.01, 50, 1e-7).fit(x, y);
        TestAssert.assertTrue(m.predictProba(new double[]{2.5}) > 0.9, "logistic high prob");
        TestAssert.assertTrue(m.predictProba(new double[]{-2.5}) < 0.1, "logistic low prob");
    }

    private static void testLasso() {
        double[][] x = {
            {1.0, 0.5, 0.1},
            {2.0, -0.5, 0.2},
            {3.0, 0.2, -0.1},
            {4.0, -0.1, 0.05},
            {5.0, 0.3, -0.2}
        };
        double[] y = {2.0, 4.0, 6.0, 8.0, 10.0};
        LassoRegressionModel m = new LassoRegressionModel(0.2, 500, 1e-7).fit(x, y);
        TestAssert.assertTrue(m.weights()[0] > 1.5, "lasso captures strong signal");
        TestAssert.assertTrue(m.nonZeroCount() >= 1, "lasso retains signal feature");
    }

    private static void testStumpAndTree() {
        double[][] x = {{0.0}, {1.0}, {2.0}, {10.0}, {11.0}, {12.0}};
        double[] y = {1.0, 1.0, 1.0, 5.0, 5.0, 5.0};
        DecisionStump stump = new DecisionStump().fit(x, y);
        TestAssert.assertNear(1.0, stump.predictRow(new double[]{0.5}), 1e-12, "stump left");
        TestAssert.assertNear(5.0, stump.predictRow(new double[]{11.5}), 1e-12, "stump right");
        TestAssert.assertTrue(stump.mseReduction() > 3.0, "stump mse reduction");

        RegressionTree tree = new RegressionTree(3, 2).fit(x, y);
        TestAssert.assertNear(1.0, tree.predictRow(new double[]{1.0}), 1e-12, "tree left");
        TestAssert.assertNear(5.0, tree.predictRow(new double[]{11.0}), 1e-12, "tree right");
    }

    private static void testRandomForestAndGbr() {
        double[][] x = {{0.0}, {1.0}, {2.0}, {3.0}, {4.0}, {5.0}};
        double[] y = {0.0, 1.0, 4.0, 9.0, 16.0, 25.0};
        RandomForestRegressor rf = new RandomForestRegressor(15, 4, 2, 7L).fit(x, y);
        double[] rfPred = rf.predict(x);
        TestAssert.assertTrue(RegressionMetrics.evaluate(y, rfPred).rSquared() > 0.85, "rf R2 > 0.85");
        TestAssert.assertTrue(rf.predictStdDev(new double[]{2.5}) >= 0.0, "rf std >= 0");

        GradientBoostedRegressor gbr = new GradientBoostedRegressor(25, 0.25, 2, 2).fit(x, y);
        double[] gbrPred = gbr.predict(x);
        TestAssert.assertTrue(RegressionMetrics.evaluate(y, gbrPred).rSquared() > 0.95, "gbr R2 > 0.95");
    }

    private static void testKernelRidge() {
        double[][] x = {{-2.0}, {-1.0}, {0.0}, {1.0}, {2.0}};
        double[] y = {4.0, 1.0, 0.0, 1.0, 4.0};
        KernelRidgeModel krr = new KernelRidgeModel(KernelRidgeModel.KernelType.RBF, 1e-3, 0.5, 2).fit(x, y);
        TestAssert.assertTrue(RegressionMetrics.evaluate(y, krr.predict(x)).rmse() < 0.05, "krr fits parabola");
    }

    private static void testOnlineSgd() {
        OnlineSgdRegressor sgd = new OnlineSgdRegressor(2, 0.5, 1e-4, OnlineSgdRegressor.Loss.HUBER, 1.0);
        for (int i = 0; i < 200; i++) {
            double x0 = (i % 5) * 0.5;
            double x1 = ((i + 2) % 3) * 0.3;
            double y = 2.0 * x0 - 1.0 * x1 + 0.5;
            sgd.update(new double[]{x0, x1}, y);
        }
        TestAssert.assertEquals(200L, sgd.updates(), "sgd update count");
        TestAssert.assertNear(2.5, sgd.predict(new double[]{1.0, 0.0}), 0.4, "sgd converges near true value");
    }
}
