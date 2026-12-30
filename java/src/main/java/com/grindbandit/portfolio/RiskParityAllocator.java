package com.grindbandit.portfolio;

/**
 * Inverse-volatility and iterative equal-risk-contribution (Risk Parity)
 * allocation weights for balancing multi-arm traffic exposure.
 */
public final class RiskParityAllocator {

    private RiskParityAllocator() {}

    public static double[] inverseVolatilityWeights(double[] volatilities) {
        int n = volatilities.length;
        double[] w = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            w[i] = 1.0 / Math.max(1e-9, volatilities[i]);
            sum += w[i];
        }
        for (int i = 0; i < n; i++) {
            w[i] /= sum;
        }
        return w;
    }

    public static double[] equalRiskContribution(double[][] covMatrix, int maxIter, double tol) {
        int n = covMatrix.length;
        double[] w = new double[n];
        double uni = 1.0 / n;
        for (int i = 0; i < n; i++) w[i] = uni;

        for (int iter = 0; iter < maxIter; iter++) {
            double[] sigmaW = new double[n];
            double portVar = 0.0;
            for (int i = 0; i < n; i++) {
                double s = 0.0;
                for (int j = 0; j < n; j++) {
                    s += covMatrix[i][j] * w[j];
                }
                sigmaW[i] = s;
                portVar += w[i] * s;
            }
            double targetRc = portVar / n;
            double maxErr = 0.0;
            double[] next = new double[n];
            double sum = 0.0;
            for (int i = 0; i < n; i++) {
                double rc = w[i] * sigmaW[i];
                maxErr = Math.max(maxErr, Math.abs(rc - targetRc));
                double factor = sigmaW[i] > 1e-12 ? Math.sqrt(Math.max(1e-12, targetRc / rc)) : 1.0;
                next[i] = w[i] * factor;
                sum += next[i];
            }
            for (int i = 0; i < n; i++) {
                w[i] = next[i] / sum;
            }
            if (maxErr <= tol) break;
        }
        return w;
    }
}
