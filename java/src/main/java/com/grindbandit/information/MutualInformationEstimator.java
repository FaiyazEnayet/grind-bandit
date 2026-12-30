package com.grindbandit.information;

/**
 * Discrete mutual information, normalized mutual information (NMI), and
 * conditional entropy estimators for categorical feature selection.
 */
public final class MutualInformationEstimator {

    private MutualInformationEstimator() {}

    public static double mutualInformation(int[] x, int[] y, int xClasses, int yClasses) {
        int n = x.length;
        if (n == 0 || y.length != n) return 0.0;
        double[][] joint = new double[xClasses][yClasses];
        double[] px = new double[xClasses];
        double[] py = new double[yClasses];

        for (int i = 0; i < n; i++) {
            joint[x[i]][y[i]] += 1.0;
            px[x[i]] += 1.0;
            py[y[i]] += 1.0;
        }
        double mi = 0.0;
        for (int i = 0; i < xClasses; i++) {
            for (int j = 0; j < yClasses; j++) {
                double pij = joint[i][j] / n;
                if (pij > 1e-15) {
                    double pxi = px[i] / n;
                    double pyj = py[j] / n;
                    mi += pij * Math.log(pij / (pxi * pyj));
                }
            }
        }
        return Math.max(0.0, mi);
    }

    public static double normalizedMutualInformation(int[] x, int[] y, int xClasses, int yClasses) {
        double mi = mutualInformation(x, y, xClasses, yClasses);
        double[] px = proportions(x, xClasses);
        double[] py = proportions(y, yClasses);
        double hx = DistributionDivergence.shannonEntropy(px);
        double hy = DistributionDivergence.shannonEntropy(py);
        double denom = Math.sqrt(hx * hy);
        return denom > 1e-12 ? mi / denom : 0.0;
    }

    private static double[] proportions(int[] arr, int k) {
        double[] c = new double[k];
        for (int v : arr) c[v] += 1.0;
        double n = Math.max(1.0, arr.length);
        for (int i = 0; i < k; i++) c[i] /= n;
        return c;
    }
}
