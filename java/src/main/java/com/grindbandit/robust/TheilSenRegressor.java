package com.grindbandit.robust;

import java.util.Arrays;

/**
 * Non-parametric Theil-Sen median-slope linear regression resistant to up to
 * 29% leverage outliers in reward trend estimation.
 */
public final class TheilSenRegressor {

    public static final class FitResult {
        public final double slope;
        public final double intercept;

        public FitResult(double slope, double intercept) {
            this.slope = slope;
            this.intercept = intercept;
        }

        public double predict(double x) {
            return intercept + slope * x;
        }
    }

    private TheilSenRegressor() {}

    public static FitResult fit(double[] x, double[] y) {
        int n = x.length;
        if (n < 2 || y.length != n) {
            throw new IllegalArgumentException("Need at least 2 matching observations");
        }
        int maxPairs = n * (n - 1) / 2;
        double[] slopes = new double[maxPairs];
        int count = 0;
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                double dx = x[j] - x[i];
                if (Math.abs(dx) > 1e-12) {
                    slopes[count++] = (y[j] - y[i]) / dx;
                }
            }
        }
        if (count == 0) {
            return new FitResult(0.0, RobustLocationScale.median(y));
        }
        double[] valid = Arrays.copyOf(slopes, count);
        Arrays.sort(valid);
        double slope = count % 2 == 1 ? valid[count / 2] : 0.5 * (valid[count / 2 - 1] + valid[count / 2]);
        double[] intercepts = new double[n];
        for (int i = 0; i < n; i++) {
            intercepts[i] = y[i] - slope * x[i];
        }
        double intercept = RobustLocationScale.median(intercepts);
        return new FitResult(slope, intercept);
    }
}
