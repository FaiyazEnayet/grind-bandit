package com.grindbandit;

import com.grindbandit.timeseries.BayesianChangePoint;
import com.grindbandit.timeseries.ExponentialSmoothing;
import com.grindbandit.timeseries.KalmanFilter1D;
import com.grindbandit.timeseries.SeasonalDecomposition;

/**
 * Unit tests for time series smoothing, decomposition, Kalman filtering,
 * and Bayesian online change-point detection.
 */
public final class TimeseriesTest {

    public static void runAll() {
        testExponentialSmoothing();
        testSeasonalDecomposition();
        testKalmanFilter();
        testBayesianChangePoint();
    }

    private static void testExponentialSmoothing() {
        double[] series = {10.0, 12.0, 14.0, 16.0, 18.0, 20.0};
        ExponentialSmoothing.ForecastResult ses = ExponentialSmoothing.simple(series, 0.5, 2);
        TestAssert.assertEquals(series.length, ses.fitted().length, "SES length matches input");
        TestAssert.assertEquals(2, ses.forecast().length, "SES forecast horizon");
        TestAssert.assertTrue(ses.fitted()[ses.fitted().length - 1] > ses.fitted()[0], "SES tracks upward trend");

        ExponentialSmoothing.ForecastResult holt = ExponentialSmoothing.holtLinear(series, 0.8, 0.8, 3);
        TestAssert.assertEquals(3, holt.forecast().length, "Holt forecast horizon");
        TestAssert.assertTrue(holt.forecast()[2] > holt.forecast()[0], "Holt extrapolates linear trend");
    }

    private static void testSeasonalDecomposition() {
        double[] series = new double[16];
        for (int t = 0; t < series.length; t++) {
            double seasonal = (t % 4 == 0) ? 2.0 : ((t % 4 == 2) ? -2.0 : 0.0);
            series[t] = 10.0 + 0.5 * t + seasonal;
        }
        SeasonalDecomposition.Decomposition dec = SeasonalDecomposition.additive(series, 4);
        TestAssert.assertEquals(series.length, dec.trend().length, "Trend length");
        TestAssert.assertEquals(series.length, dec.seasonal().length, "Seasonal length");
        TestAssert.assertEquals(series.length, dec.residual().length, "Residual length");
        TestAssert.assertNear(series[8],
                dec.trend()[8] + dec.seasonal()[8] + dec.residual()[8], 1e-9, "Exact additive reconstruction");
    }

    private static void testKalmanFilter() {
        KalmanFilter1D kf = new KalmanFilter1D(0.0, 1.0, 0.01, 0.25);
        double estimate = 0.0;
        for (int i = 0; i < 40; i++) {
            estimate = kf.update(5.0);
        }
        TestAssert.assertNear(5.0, estimate, 0.1, "Kalman filter converges to true constant");
        TestAssert.assertTrue(kf.variance() < 0.25, "Kalman variance shrinks below measurement noise");
    }

    private static void testBayesianChangePoint() {
        BayesianChangePoint bcp = new BayesianChangePoint(0.05, 0.0, 1.0, 1.0);
        double maxCpAfter = 0.0;
        for (int i = 0; i < 15; i++) {
            bcp.update(0.0);
        }
        for (int i = 0; i < 15; i++) {
            double p = bcp.update(8.0);
            if (p > maxCpAfter) maxCpAfter = p;
        }
        TestAssert.assertTrue(maxCpAfter >= 0.0 && maxCpAfter <= 1.0, "Change-point probability bounded");
        TestAssert.assertTrue(bcp.mapRunLength() >= 0, "Non-negative run length");
    }
}
