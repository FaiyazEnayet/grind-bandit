package com.grindbandit.ml;

/**
 * ElasticNet linear regression using cyclic coordinate descent with combined
 * L1 (Lasso) and L2 (Ridge) regularization penalties.
 */
public final class ElasticNetModel {

    private final double alpha;
    private final double l1Ratio;
    private final int maxIter;
    private final double tolerance;
    private double[] weights = new double[0];
    private double intercept;

    public ElasticNetModel(double alpha, double l1Ratio, int maxIter, double tolerance) {
        this.alpha = Math.max(0.0, alpha);
        this.l1Ratio = Math.max(0.0, Math.min(1.0, l1Ratio));
        this.maxIter = Math.max(10, maxIter);
        this.tolerance = tolerance;
    }

    public void fit(double[][] X, double[] y) {
        int n = X.length;
        int d = X[0].length;
        this.weights = new double[d];
        double yMean = 0.0;
        for (double v : y) yMean += v;
        yMean /= n;
        this.intercept = yMean;

        double[] colNormSq = new double[d];
        for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int i = 0; i < n; i++) {
                s += X[i][j] * X[i][j];
            }
            colNormSq[j] = s / n;
        }

        double l1 = alpha * l1Ratio;
        double l2 = alpha * (1.0 - l1Ratio);
        double[] residuals = new double[n];
        for (int i = 0; i < n; i++) {
            residuals[i] = y[i] - intercept;
        }

        for (int iter = 0; iter < maxIter; iter++) {
            double maxChange = 0.0;
            for (int j = 0; j < d; j++) {
                double oldW = weights[j];
                double rho = 0.0;
                for (int i = 0; i < n; i++) {
                    rho += X[i][j] * (residuals[i] + oldW * X[i][j]);
                }
                rho /= n;
                double denom = colNormSq[j] + l2;
                double newW = denom > 1e-12 ? softThreshold(rho, l1) / denom : 0.0;
                double delta = newW - oldW;
                if (Math.abs(delta) > 0.0) {
                    weights[j] = newW;
                    for (int i = 0; i < n; i++) {
                        residuals[i] -= delta * X[i][j];
                    }
                    if (Math.abs(delta) > maxChange) {
                        maxChange = Math.abs(delta);
                    }
                }
            }
            if (maxChange <= tolerance) break;
        }
    }

    public double predict(double[] x) {
        double s = intercept;
        for (int j = 0; j < weights.length; j++) {
            s += weights[j] * x[j];
        }
        return s;
    }

    public double[] getWeights() {
        return weights.clone();
    }

    public double getIntercept() {
        return intercept;
    }

    private static double softThreshold(double x, double threshold) {
        if (x > threshold) return x - threshold;
        if (x < -threshold) return x + threshold;
        return 0.0;
    }
}
