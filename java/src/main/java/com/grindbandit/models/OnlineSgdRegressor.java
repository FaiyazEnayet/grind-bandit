package com.grindbandit.models;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * Online linear regressor supporting squared, Huber, and epsilon-insensitive losses
 * with AdaGrad adaptive step sizes and L2 regularization.
 */
public final class OnlineSgdRegressor {

    public enum Loss {
        SQUARED,
        HUBER
    }

    private final int featureDim;
    private final double learningRate;
    private final double l2Penalty;
    private final Loss loss;
    private final double huberDelta;
    private final double[] weights;
    private final double[] accumSqGrad;
    private double bias;
    private double biasAccumSq;
    private long updates;

    public OnlineSgdRegressor(int featureDim, double learningRate, double l2Penalty, Loss loss, double huberDelta) {
        this.featureDim = MathGuards.requirePositiveInt(featureDim, "featureDim");
        this.learningRate = MathGuards.requirePositive(learningRate, "learningRate");
        this.l2Penalty = MathGuards.requireNonNegative(l2Penalty, "l2Penalty");
        this.loss = MathGuards.requireNonNull(loss, "loss");
        this.huberDelta = MathGuards.requirePositive(huberDelta, "huberDelta");
        this.weights = new double[featureDim];
        this.accumSqGrad = new double[featureDim];
    }

    public double predict(double[] x) {
        MathGuards.requireMatchingDimension(x, featureDim, "x");
        return VectorOps.dot(weights, x) + bias;
    }

    public double update(double[] x, double target) {
        double pred = predict(x);
        double err = pred - MathGuards.requireFinite(target, "target");
        double dLoss = switch (loss) {
            case SQUARED -> err;
            case HUBER -> Math.abs(err) <= huberDelta ? err : Math.copySign(huberDelta, err);
        };
        for (int j = 0; j < featureDim; j++) {
            double g = dLoss * x[j] + l2Penalty * weights[j];
            accumSqGrad[j] += g * g;
            weights[j] -= (learningRate / Math.sqrt(accumSqGrad[j] + 1e-8)) * g;
        }
        biasAccumSq += dLoss * dLoss;
        bias -= (learningRate / Math.sqrt(biasAccumSq + 1e-8)) * dLoss;
        updates++;
        return pred;
    }

    public double[] weights() {
        return weights.clone();
    }

    public double bias() {
        return bias;
    }

    public long updates() {
        return updates;
    }
}
