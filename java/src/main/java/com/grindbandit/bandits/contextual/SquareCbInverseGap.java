package com.grindbandit.bandits.contextual;

import com.grindbandit.bandits.AdversarialBandits;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * SquareCB Inverse-Gap Weighting (Foster and Rakhlin 2020) reducing contextual
 * bandits to online squared-loss regression with exact sampling propensities.
 */
public final class SquareCbInverseGap {

    public record ActionDistribution(int chosenArm, double[] probabilities, double chosenPropensity) {
    }

    private final double gamma;

    public SquareCbInverseGap(double gamma) {
        this.gamma = MathGuards.requirePositive(gamma, "gamma");
    }

    /**
     * Computes inverse-gap weighting probabilities given predicted losses (lower is better)
     * or converts predicted rewards via {@link #probabilitiesFromRewards(double[])}.
     */
    public double[] probabilitiesFromLosses(double[] predictedLosses) {
        MathGuards.requireNonEmpty(predictedLosses, "predictedLosses");
        int k = predictedLosses.length;
        if (k == 1) {
            return new double[]{1.0};
        }
        int bestIdx = VectorOps.argmin(predictedLosses);
        double bestLoss = predictedLosses[bestIdx];
        double[] probs = new double[k];
        double nonBestSum = 0.0;
        for (int a = 0; a < k; a++) {
            if (a != bestIdx) {
                double gap = Math.max(0.0, predictedLosses[a] - bestLoss);
                probs[a] = 1.0 / (k + gamma * gap);
                nonBestSum += probs[a];
            }
        }
        probs[bestIdx] = Math.max(0.0, 1.0 - nonBestSum);
        return probs;
    }

    public double[] probabilitiesFromRewards(double[] predictedRewards) {
        MathGuards.requireNonEmpty(predictedRewards, "predictedRewards");
        double maxR = VectorOps.max(predictedRewards);
        double[] losses = new double[predictedRewards.length];
        for (int i = 0; i < predictedRewards.length; i++) {
            losses[i] = maxR - predictedRewards[i];
        }
        return probabilitiesFromLosses(losses);
    }

    public ActionDistribution sampleFromRewards(double[] predictedRewards, DeterministicRng rng) {
        double[] probs = probabilitiesFromRewards(predictedRewards);
        int chosen = AdversarialBandits.sampleCategorical(probs, rng);
        return new ActionDistribution(chosen, probs, probs[chosen]);
    }

    public double gamma() {
        return gamma;
    }

    /**
     * Computes theoretical SquareCB scaling gamma = sqrt(K * T / regretBound).
     */
    public static double recommendedGamma(int numActions, int horizon, double regretScale) {
        MathGuards.requireAtLeast(numActions, 2, "numActions");
        MathGuards.requirePositiveInt(horizon, "horizon");
        MathGuards.requirePositive(regretScale, "regretScale");
        return Math.sqrt((double) numActions * horizon / regretScale);
    }
}
