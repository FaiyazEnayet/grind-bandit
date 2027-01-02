package com.grindbandit.bandits.contextual;

import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;

/**
 * Disjoint LinUCB (Li et al. 2010) maintaining per-arm ridge design matrix A_a
 * and reward-weighted vector b_a for contextual recommendation with upper confidence bounds.
 */
public final class DisjointLinUcb {

    public record Decision(
            int chosenArm,
            double[] expectedRewards,
            double[] bonuses,
            double[] ucbScores,
            double[] actionProbabilities) {
    }

    private final int numArms;
    private final int featureDim;
    private final double alpha;
    private final double lambda;
    private final double[][][] designA;
    private final double[][] rewardB;
    private final int[] pulls;
    private long totalSteps;

    public DisjointLinUcb(int numArms, int featureDim, double alpha, double lambda) {
        this.numArms = MathGuards.requireAtLeast(numArms, 2, "numArms");
        this.featureDim = MathGuards.requirePositiveInt(featureDim, "featureDim");
        this.alpha = MathGuards.requireNonNegative(alpha, "alpha");
        this.lambda = MathGuards.requirePositive(lambda, "lambda");
        this.designA = new double[numArms][][];
        this.rewardB = new double[numArms][featureDim];
        this.pulls = new int[numArms];
        for (int a = 0; a < numArms; a++) {
            this.designA[a] = MatrixOps.scaledIdentity(featureDim, lambda);
        }
    }

    public Decision score(double[][] armContexts) {
        validateContexts(armContexts);
        double[] means = new double[numArms];
        double[] bonuses = new double[numArms];
        double[] ucbs = new double[numArms];
        int bestArm = 0;
        double bestUcb = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < numArms; a++) {
            double[] x = armContexts[a];
            double[] theta = LinearSolver.solveSpd(designA[a], rewardB[a]);
            double[] invAx = LinearSolver.solveSpd(designA[a], x);
            double mean = VectorOps.dot(theta, x);
            double variance = Math.max(0.0, VectorOps.dot(x, invAx));
            double bonus = alpha * Math.sqrt(variance);
            double ucb = mean + bonus;
            means[a] = mean;
            bonuses[a] = bonus;
            ucbs[a] = ucb;
            if (ucb > bestUcb) {
                bestUcb = ucb;
                bestArm = a;
            }
        }
        double[] probs = new double[numArms];
        probs[bestArm] = 1.0;
        return new Decision(bestArm, means, bonuses, ucbs, probs);
    }

    public void update(int arm, double[] context, double reward) {
        if (arm < 0 || arm >= numArms) {
            throw new IndexOutOfBoundsException("arm=" + arm);
        }
        MathGuards.requireMatchingDimension(context, featureDim, "context");
        MathGuards.requireFiniteVector(context, "context");
        MathGuards.requireFinite(reward, "reward");
        MatrixOps.addOuterInPlace(designA[arm], context, 1.0);
        VectorOps.axpyInPlace(rewardB[arm], reward, context);
        pulls[arm]++;
        totalSteps++;
    }

    public double[] theta(int arm) {
        if (arm < 0 || arm >= numArms) {
            throw new IndexOutOfBoundsException("arm=" + arm);
        }
        return LinearSolver.solveSpd(designA[arm], rewardB[arm]);
    }

    public int pulls(int arm) {
        return pulls[arm];
    }

    public long totalSteps() {
        return totalSteps;
    }

    public int numArms() {
        return numArms;
    }

    public int featureDim() {
        return featureDim;
    }

    public double alpha() {
        return alpha;
    }

    public double lambda() {
        return lambda;
    }

    private void validateContexts(double[][] armContexts) {
        MathGuards.requireNonNull(armContexts, "armContexts");
        if (armContexts.length != numArms) {
            throw new IllegalArgumentException("Expected " + numArms + " arm contexts, got " + armContexts.length);
        }
        for (int a = 0; a < numArms; a++) {
            MathGuards.requireMatchingDimension(armContexts[a], featureDim, "armContexts[" + a + "]");
            MathGuards.requireFiniteVector(armContexts[a], "armContexts[" + a + "]");
        }
    }
}
