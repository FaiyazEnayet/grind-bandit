package com.grindbandit.bandits.nonstationary;

import java.util.Arrays;
import java.util.Random;

/**
 * EXP3.S adversarial non-stationary bandit algorithm mixing weight updates
 * with uniform share parameter alpha.
 */
public final class Exp3SBandit {

    private final int numArms;
    private final double gamma;
    private final double alpha;
    private final double[] weights;
    private final Random rng;

    public Exp3SBandit(int numArms, double gamma, double alpha, long seed) {
        this.numArms = numArms;
        this.gamma = Math.max(0.01, Math.min(1.0, gamma));
        this.alpha = Math.max(0.0, Math.min(0.5, alpha));
        this.weights = new double[numArms];
        Arrays.fill(this.weights, 1.0);
        this.rng = new Random(seed);
    }

    public double[] probabilities() {
        double sum = 0.0;
        for (double w : weights) sum += w;
        double[] p = new double[numArms];
        for (int a = 0; a < numArms; a++) {
            p[a] = (1.0 - gamma) * (weights[a] / Math.max(1e-12, sum)) + gamma / numArms;
        }
        return p;
    }

    public int selectArm() {
        double[] p = probabilities();
        double u = rng.nextDouble();
        double cdf = 0.0;
        for (int a = 0; a < numArms; a++) {
            cdf += p[a];
            if (u <= cdf) return a;
        }
        return numArms - 1;
    }

    public void update(int arm, double reward, double chosenProb) {
        double estReward = reward / Math.max(1e-6, chosenProb);
        double wSum = 0.0;
        for (double w : weights) wSum += w;
        double mix = (Math.E * alpha / numArms) * wSum;
        for (int a = 0; a < numArms; a++) {
            double mult = (a == arm) ? Math.exp((gamma * estReward) / numArms) : 1.0;
            weights[a] = weights[a] * mult + mix;
        }
        // Renormalize to prevent overflow
        double maxW = 0.0;
        for (double w : weights) if (w > maxW) maxW = w;
        if (maxW > 1e100) {
            for (int a = 0; a < numArms; a++) weights[a] /= maxW;
        }
    }
}
