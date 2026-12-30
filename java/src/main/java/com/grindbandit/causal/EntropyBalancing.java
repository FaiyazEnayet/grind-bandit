package com.grindbandit.causal;

import com.grindbandit.linalg.DenseMatrix;
import com.grindbandit.linalg.DenseVector;

import java.util.Arrays;

/**
 * Hainmueller Entropy Balancing solver computing minimum-entropy control
 * weights matching treated covariate moment targets exactly.
 */
public final class EntropyBalancing {

    public static final class BalanceResult {
        public final double[] weights;
        public final double[] dualLambda;
        public final double maxMomentError;
        public final int iterations;
        public final boolean converged;

        public BalanceResult(
                double[] weights,
                double[] dualLambda,
                double maxMomentError,
                int iterations,
                boolean converged) {
            this.weights = weights;
            this.dualLambda = dualLambda;
            this.maxMomentError = maxMomentError;
            this.iterations = iterations;
            this.converged = converged;
        }
    }

    private EntropyBalancing() {}

    public static BalanceResult fit(
            double[][] controlCovariates,
            double[] targetMeans,
            int maxIter,
            double tolerance) {
        int n = controlCovariates.length;
        int d = targetMeans.length;
        double[] baseWeights = new double[n];
        Arrays.fill(baseWeights, 1.0 / n);
        double[] lambda = new double[d];
        double[] weights = new double[n];

        boolean converged = false;
        int iter = 0;
        double maxErr = Double.POSITIVE_INFINITY;

        for (; iter < maxIter; iter++) {
            double logZ = computeWeights(controlCovariates, targetMeans, baseWeights, lambda, weights);
            if (!Double.isFinite(logZ)) break;

            double[] grad = new double[d];
            maxErr = 0.0;
            for (int j = 0; j < d; j++) {
                double sum = 0.0;
                for (int i = 0; i < n; i++) {
                    sum += weights[i] * (controlCovariates[i][j] - targetMeans[j]);
                }
                grad[j] = sum;
                if (Math.abs(sum) > maxErr) maxErr = Math.abs(sum);
            }
            if (maxErr <= tolerance) {
                converged = true;
                break;
            }

            double[][] hData = new double[d][d];
            for (int j = 0; j < d; j++) {
                for (int k = j; k < d; k++) {
                    double s = 0.0;
                    for (int i = 0; i < n; i++) {
                        s += weights[i]
                                * (controlCovariates[i][j] - targetMeans[j])
                                * (controlCovariates[i][k] - targetMeans[k]);
                    }
                    double val = s + (j == k ? 1e-8 : 0.0);
                    hData[j][k] = val;
                    hData[k][j] = val;
                }
            }
            DenseMatrix hess = DenseMatrix.fromArray(hData);
            double[] step = hess.inverse().multiply(DenseVector.wrapCopy(grad)).toArray();
            for (int j = 0; j < d; j++) {
                lambda[j] -= step[j];
            }
        }
        computeWeights(controlCovariates, targetMeans, baseWeights, lambda, weights);
        return new BalanceResult(weights, lambda, maxErr, iter, converged);
    }

    private static double computeWeights(
            double[][] x, double[] target, double[] base, double[] lambda, double[] out) {
        int n = x.length;
        int d = target.length;
        double[] logits = new double[n];
        double maxLogit = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            double s = Math.log(Math.max(1e-15, base[i]));
            for (int j = 0; j < d; j++) {
                s += lambda[j] * (x[i][j] - target[j]);
            }
            logits[i] = s;
            if (s > maxLogit) maxLogit = s;
        }
        double sumExp = 0.0;
        for (int i = 0; i < n; i++) {
            out[i] = Math.exp(logits[i] - maxLogit);
            sumExp += out[i];
        }
        for (int i = 0; i < n; i++) {
            out[i] /= sumExp;
        }
        return maxLogit + Math.log(sumExp);
    }
}
