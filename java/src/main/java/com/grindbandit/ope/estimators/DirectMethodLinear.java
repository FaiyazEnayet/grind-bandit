package com.grindbandit.ope.estimators;

import com.grindbandit.linalg.DenseMatrix;
import com.grindbandit.linalg.DenseVector;

/**
 * Per-action ridge-regularized linear Direct Method (DM) reward model
 * for contextual bandit off-policy evaluation.
 */
public final class DirectMethodLinear {

    private final int numActions;
    private final int dim;
    private final double ridge;
    private final double[][] weights;
    private final int[] counts;

    public DirectMethodLinear(int numActions, int dim, double ridge) {
        if (numActions < 1 || dim < 1) {
            throw new IllegalArgumentException("numActions and dim must be positive");
        }
        this.numActions = numActions;
        this.dim = dim;
        this.ridge = Math.max(1e-8, ridge);
        this.weights = new double[numActions][dim];
        this.counts = new int[numActions];
    }

    public void fit(double[][] contexts, int[] actions, double[] rewards) {
        int n = contexts.length;
        if (actions.length != n || rewards.length != n) {
            throw new IllegalArgumentException("Input array lengths must match");
        }
        for (int a = 0; a < numActions; a++) {
            double[][] ata = new double[dim][dim];
            double[] aty = new double[dim];
            int count = 0;
            for (int d = 0; d < dim; d++) ata[d][d] = ridge;
            for (int i = 0; i < n; i++) {
                if (actions[i] != a) continue;
                count++;
                double[] x = contexts[i];
                double y = rewards[i];
                for (int r = 0; r < dim; r++) {
                    aty[r] += x[r] * y;
                    for (int c = 0; c < dim; c++) {
                        ata[r][c] += x[r] * x[c];
                    }
                }
            }
            counts[a] = count;
            if (count > 0) {
                DenseVector sol = DenseMatrix.fromArray(ata).solve(DenseVector.wrapCopy(aty));
                for (int d = 0; d < dim; d++) weights[a][d] = sol.get(d);
            }
        }
    }

    public double predict(double[] context, int action) {
        double[] w = weights[action];
        double s = 0.0;
        for (int d = 0; d < dim; d++) s += w[d] * context[d];
        return s;
    }

    public double[][] predictMatrix(double[][] contexts) {
        double[][] preds = new double[contexts.length][numActions];
        for (int i = 0; i < contexts.length; i++) {
            for (int a = 0; a < numActions; a++) {
                preds[i][a] = predict(contexts[i], a);
            }
        }
        return preds;
    }

    public double evaluate(double[][] contexts, double[][] targetProbs) {
        double total = 0.0;
        for (int i = 0; i < contexts.length; i++) {
            double expected = 0.0;
            for (int a = 0; a < numActions; a++) {
                expected += targetProbs[i][a] * predict(contexts[i], a);
            }
            total += expected;
        }
        return contexts.length == 0 ? 0.0 : total / contexts.length;
    }

    public int actionCount(int action) {
        return counts[action];
    }
}
