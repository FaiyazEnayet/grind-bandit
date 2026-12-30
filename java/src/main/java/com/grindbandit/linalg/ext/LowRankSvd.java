package com.grindbandit.linalg.ext;

/**
 * Truncated low-rank Singular Value Decomposition computed via eigendecomposition
 * of the Gram matrix A^T A, suitable for compact context projection and PCA.
 */
public final class LowRankSvd {

    public static final class Factors {
        public final double[][] u;
        public final double[] singularValues;
        public final double[][] v;

        public Factors(double[][] u, double[] singularValues, double[][] v) {
            this.u = u;
            this.singularValues = singularValues;
            this.v = v;
        }
    }

    private LowRankSvd() {}

    public static Factors compute(double[][] matrix, int rank) {
        int m = matrix.length;
        int n = matrix[0].length;
        int k = Math.max(1, Math.min(rank, Math.min(m, n)));

        double[][] ata = new double[n][n];
        for (int i = 0; i < m; i++) {
            for (int r = 0; r < n; r++) {
                double air = matrix[i][r];
                for (int c = r; c < n; c++) {
                    ata[r][c] += air * matrix[i][c];
                }
            }
        }
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < r; c++) ata[r][c] = ata[c][r];
        }

        JacobiEigen.Result eig = JacobiEigen.decompose(ata, 1e-12, 200);
        double[] sigmas = new double[k];
        double[][] v = new double[n][k];
        double[][] u = new double[m][k];

        for (int j = 0; j < k; j++) {
            sigmas[j] = Math.sqrt(Math.max(0.0, eig.eigenvalues[j]));
            for (int r = 0; r < n; r++) v[r][j] = eig.eigenvectors[r][j];
            if (sigmas[j] > 1e-12) {
                for (int i = 0; i < m; i++) {
                    double s = 0.0;
                    for (int r = 0; r < n; r++) s += matrix[i][r] * v[r][j];
                    u[i][j] = s / sigmas[j];
                }
            }
        }
        return new Factors(u, sigmas, v);
    }

    public static double[][] reconstruct(Factors f) {
        int m = f.u.length;
        int n = f.v.length;
        int k = f.singularValues.length;
        double[][] out = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double s = 0.0;
                for (int r = 0; r < k; r++) {
                    s += f.u[i][r] * f.singularValues[r] * f.v[j][r];
                }
                out[i][j] = s;
            }
        }
        return out;
    }
}
