package com.grindbandit.bandits.nonstationary;

/**
 * Discounted UCB (D-UCB) applying exponential forgetting factor gamma to
 * historical pull counts and cumulative reward sums.
 */
public final class DiscountedUcb {

    private final int numArms;
    private final double gamma;
    private final double explorationC;
    private final double[] effCounts;
    private final double[] effSums;
    private double totalEffPulls;

    public DiscountedUcb(int numArms, double gamma, double explorationC) {
        this.numArms = numArms;
        this.gamma = Math.max(0.5, Math.min(1.0, gamma));
        this.explorationC = explorationC;
        this.effCounts = new double[numArms];
        this.effSums = new double[numArms];
    }

    public int selectArm() {
        for (int a = 0; a < numArms; a++) {
            if (effCounts[a] < 1e-6) return a;
        }
        double logN = Math.log(Math.max(2.0, totalEffPulls));
        int best = 0;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < numArms; a++) {
            double mean = effSums[a] / effCounts[a];
            double bonus = explorationC * Math.sqrt(logN / effCounts[a]);
            if (mean + bonus > bestScore) {
                bestScore = mean + bonus;
                best = a;
            }
        }
        return best;
    }

    public void update(int arm, double reward) {
        totalEffPulls = 0.0;
        for (int a = 0; a < numArms; a++) {
            effCounts[a] *= gamma;
            effSums[a] *= gamma;
            totalEffPulls += effCounts[a];
        }
        effCounts[arm] += 1.0;
        effSums[arm] += reward;
        totalEffPulls += 1.0;
    }
}
