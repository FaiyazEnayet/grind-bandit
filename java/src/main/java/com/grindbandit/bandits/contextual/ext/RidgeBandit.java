package com.grindbandit.bandits.contextual.ext;

import com.grindbandit.linalg.ext.CholeskyDecomposition;

/**
 * Per-arm online ridge-regression contextual bandit supporting deterministic
 * greedy or optimistic upper-confidence action selection via Cholesky solves.
 */
public final class RidgeBandit {

    private final int numActions;
    private final int dim;
    private final double alpha;
    private final double[][][] gram;
    private final double[][] rhs;

    public RidgeBandit(int numActions, int dim, double lambda, double alpha) {
        this.numActions = numActions;
        this.dim = dim;
        this.alpha = alpha;
        this.gram = new double[numActions][dim][dim];
        this.rhs = new double[numActions][dim];
        for (int a = 0; a < numActions; a++) {
            for (int d = 0; d < dim; d++) gram[a][d][d] = Math.max(1e-6, lambda);
        }
    }

    public double score(double[] context, int action) {
        CholeskyDecomposition chol = new CholeskyDecomposition(gram[action]);
        double[] theta = chol.solve(rhs[action]);
        double[] invX = chol.solve(context);
        double mean = 0.0;
        double quad = 0.0;
        for (int d = 0; d < dim; d++) {
            mean += theta[d] * context[d];
            quad += context[d] * invX[d];
        }
        return mean + alpha * Math.sqrt(Math.max(0.0, quad));
    }

    public int selectAction(double[] context) {
        int best = 0;
        double bestScore = score(context, 0);
        for (int a = 1; a < numActions; a++) {
            double s = score(context, a);
            if (s > bestScore) {
                bestScore = s;
                best = a;
            }
        }
        return best;
    }

    public void update(double[] context, int action, double reward) {
        for (int r = 0; r < dim; r++) {
            rhs[action][r] += reward * context[r];
            for (int c = 0; c < dim; c++) {
                gram[action][r][c] += context[r] * context[c];
            }
        }
    }
}
