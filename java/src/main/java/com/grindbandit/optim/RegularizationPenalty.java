package com.grindbandit.optim;

import com.grindbandit.math.MathGuards;

/**
 * Common regularization penalties, proximal operators (soft-thresholding), and
 * robust Huber loss functions for reward modeling and policy learning.
 */
public final class RegularizationPenalty {

    private RegularizationPenalty() {
    }

    public static double l2Penalty(double[] weights, double lambda) {
        MathGuards.requireNonNegative(lambda, "lambda");
        double sumSq = 0.0;
        for (double w : weights) {
            sumSq += w * w;
        }
        return 0.5 * lambda * sumSq;
    }

    public static double l1Penalty(double[] weights, double lambda) {
        MathGuards.requireNonNegative(lambda, "lambda");
        double sumAbs = 0.0;
        for (double w : weights) {
            sumAbs += Math.abs(w);
        }
        return lambda * sumAbs;
    }

    public static double elasticNetPenalty(double[] weights, double lambda, double l1Ratio) {
        MathGuards.requireProbability(l1Ratio, "l1Ratio");
        return l1Penalty(weights, lambda * l1Ratio) + l2Penalty(weights, lambda * (1.0 - l1Ratio));
    }

    public static double softThreshold(double value, double threshold) {
        MathGuards.requireNonNegative(threshold, "threshold");
        if (value > threshold) {
            return value - threshold;
        }
        if (value < -threshold) {
            return value + threshold;
        }
        return 0.0;
    }

    public static double[] proximalL1(double[] weights, double threshold) {
        double[] out = new double[weights.length];
        for (int i = 0; i < weights.length; i++) {
            out[i] = softThreshold(weights[i], threshold);
        }
        return out;
    }

    public static double huberLoss(double residual, double delta) {
        MathGuards.requirePositive(delta, "delta");
        double a = Math.abs(residual);
        if (a <= delta) {
            return 0.5 * a * a;
        }
        return delta * (a - 0.5 * delta);
    }

    public static double huberGrad(double residual, double delta) {
        MathGuards.requirePositive(delta, "delta");
        if (residual > delta) {
            return delta;
        }
        if (residual < -delta) {
            return -delta;
        }
        return residual;
    }
}
