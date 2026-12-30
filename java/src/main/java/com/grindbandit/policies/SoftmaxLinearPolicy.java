package com.grindbandit.policies;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.VectorOps;
import java.util.List;

/**
 * Temperature-scaled softmax linear policy matching
 * {@code ope_policy_learning.softmax_policy_probabilities} identically.
 */
public final class SoftmaxLinearPolicy {

    public static final double DEFAULT_TEMPERATURE = 1.0;

    private final double[] theta;
    private final double temperature;

    public SoftmaxLinearPolicy(double[] theta, double temperature) {
        this.theta = VectorOps.copy(MathGuards.requireFiniteVector(theta, "theta"));
        this.temperature = MathGuards.requirePositive(temperature, "temperature");
    }

    public SoftmaxLinearPolicy(double[] theta) {
        this(theta, DEFAULT_TEMPERATURE);
    }

    public double[] theta() {
        return VectorOps.copy(theta);
    }

    public double temperature() {
        return temperature;
    }

    public double[] probabilities(List<double[]> contexts) {
        return probabilities(contexts, theta, temperature);
    }

    /**
     * Exact parity with Python {@code softmax_policy_probabilities(contexts, theta, temperature)}.
     */
    public static double[] probabilities(
            List<double[]> contexts, double[] theta, double temperature) {
        MathGuards.requirePositive(temperature, "temperature");
        MathGuards.requireFiniteVector(theta, "theta");
        MathGuards.requireNonEmpty(contexts, "contexts");
        double[] scores = new double[contexts.size()];
        for (int i = 0; i < contexts.size(); i++) {
            double[] ctx = contexts.get(i);
            MathGuards.requireMatchingDimension(ctx, theta.length, "contexts[" + i + "]");
            MathGuards.requireFiniteVector(ctx, "contexts[" + i + "]");
            scores[i] = MathGuards.requireFinite(
                    VectorOps.dot(theta, ctx) / temperature, "scores[" + i + "]");
        }
        return SpecialFunctions.softmax(scores);
    }
}
