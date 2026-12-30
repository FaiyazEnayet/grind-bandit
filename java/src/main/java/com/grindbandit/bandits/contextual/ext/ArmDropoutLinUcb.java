package com.grindbandit.bandits.contextual.ext;

import com.grindbandit.linalg.ext.CholeskyDecomposition;
import java.util.Set;

/**
 * LinUCB variant supporting dynamic per-round action masking (sleeping bandits)
 * where only a subset of arms is eligible at each decision step.
 */
public final class ArmDropoutLinUcb {

    private final int dim;
    private final double alpha;
    private final double[][][] gram;
    private final double[][] rhs;

    public ArmDropoutLinUcb(int numActions, int dim, double lambda, double alpha) {
        this.dim = dim;
        this.alpha = alpha;
        this.gram = new double[numActions][dim][dim];
        this.rhs = new double[numActions][dim];
        for (int a = 0; a < numActions; a++) {
            for (int d = 0; d < dim; d++) gram[a][d][d] = Math.max(1e-6, lambda);
        }
    }

    public int selectAction(double[] context, Set<Integer> availableArms) {
        if (availableArms == null || availableArms.isEmpty()) {
            throw new IllegalArgumentException("At least one arm must be available");
        }
        int bestArm = -1;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int arm : availableArms) {
            CholeskyDecomposition chol = new CholeskyDecomposition(gram[arm]);
            double[] theta = chol.solve(rhs[arm]);
            double[] invX = chol.solve(context);
            double mean = 0.0;
            double quad = 0.0;
            for (int d = 0; d < dim; d++) {
                mean += theta[d] * context[d];
                quad += context[d] * invX[d];
            }
            double ucb = mean + alpha * Math.sqrt(Math.max(0.0, quad));
            if (ucb > bestScore) {
                bestScore = ucb;
                bestArm = arm;
            }
        }
        return bestArm;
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
