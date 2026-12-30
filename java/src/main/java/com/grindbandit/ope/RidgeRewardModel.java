package com.grindbandit.ope;

import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.List;

/**
 * Out-of-fold ridge regression reward model used by contextual doubly robust
 * evaluation and policy learning.
 */
public final class RidgeRewardModel {

    private final double[] weights;
    private final double[] rewardBounds;

    public RidgeRewardModel(double[] weights, double[] rewardBounds) {
        this.weights = VectorOps.copy(MathGuards.requireFiniteVector(weights, "weights"));
        this.rewardBounds = ContextualPolicyGate.validateRewardBounds(rewardBounds);
    }

    public double[] weights() {
        return VectorOps.copy(weights);
    }

    public double predict(double[] context) {
        MathGuards.requireMatchingDimension(context, weights.length, "context");
        double pred = VectorOps.dot(weights, context);
        if (rewardBounds != null) {
            return MathGuards.clamp(pred, rewardBounds[0], rewardBounds[1]);
        }
        return pred;
    }

    public static RidgeRewardModel fit(
            List<double[]> contexts, double[] rewards, double ridgeLambda, double[] rewardBounds) {
        MathGuards.requireNonEmpty(contexts, "contexts");
        MathGuards.requirePositive(ridgeLambda, "ridgeLambda");
        if (contexts.size() != rewards.length) {
            throw new IllegalArgumentException("contexts and rewards must have identical lengths");
        }
        double[][] x = contexts.toArray(new double[0][]);
        double[] w = LinearSolver.solveRidge(x, rewards, ridgeLambda);
        return new RidgeRewardModel(w, rewardBounds);
    }

    /**
     * Fits one ridge reward model per fold excluding rows in that fold.
     */
    public static RidgeRewardModel[] fitCrossFitted(
            List<ContextualPolicyGate.ParsedRow> rows,
            int[] rowFolds,
            int numFolds,
            double ridgeLambda,
            double[] rewardBounds) {
        RidgeRewardModel[] models = new RidgeRewardModel[numFolds];
        for (int f = 0; f < numFolds; f++) {
            int trainCount = 0;
            for (int rf : rowFolds) {
                if (rf != f) {
                    trainCount++;
                }
            }
            if (trainCount == 0) {
                throw new IllegalArgumentException("Fold " + f + " has no training rows");
            }
            double[][] x = new double[trainCount][];
            double[] y = new double[trainCount];
            int idx = 0;
            for (int i = 0; i < rows.size(); i++) {
                if (rowFolds[i] != f) {
                    x[idx] = rows.get(i).chosenContext();
                    y[idx] = rows.get(i).reward();
                    idx++;
                }
            }
            int d = x[0].length;
            double[] w = LinearSolver.solveRidge(x, y, ridgeLambda);
            MathGuards.requireMatchingDimension(w, d, "ridgeWeights");
            models[f] = new RidgeRewardModel(w, rewardBounds);
        }
        return models;
    }
}
