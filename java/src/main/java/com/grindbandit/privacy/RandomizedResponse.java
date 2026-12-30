package com.grindbandit.privacy;

import java.util.Random;

/**
 * Warner's Randomized Response mechanism for local differential privacy over
 * binary feedback signals with unbiased mean debiasing.
 */
public final class RandomizedResponse {

    private final double truthProbability;

    public RandomizedResponse(double epsilon) {
        if (epsilon <= 0.0) {
            throw new IllegalArgumentException("epsilon must be positive");
        }
        double e = Math.exp(epsilon);
        this.truthProbability = e / (e + 1.0);
    }

    public int perturb(int bit, Random rng) {
        boolean truthful = rng.nextDouble() < truthProbability;
        return truthful ? bit : (1 - bit);
    }

    public double debiasMean(double observedPositiveRate) {
        double denom = 2.0 * truthProbability - 1.0;
        if (Math.abs(denom) < 1e-12) {
            return 0.5;
        }
        double est = (observedPositiveRate + truthProbability - 1.0) / denom;
        return Math.max(0.0, Math.min(1.0, est));
    }

    public double truthProbability() {
        return truthProbability;
    }
}
