package com.grindbandit.bandits.constraints;

/**
 * Tracks arm pull costs against a fixed global budget and ranks arms by
 * value-per-unit-cost (bang-for-buck) ratio.
 */
public final class BudgetedBandit {

    private final double[] armCosts;
    private double remainingBudget;

    public BudgetedBandit(double[] armCosts, double totalBudget) {
        this.armCosts = armCosts.clone();
        this.remainingBudget = Math.max(0.0, totalBudget);
    }

    public int selectArm(double[] estimatedRewards) {
        int best = -1;
        double bestRatio = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < armCosts.length; a++) {
            if (armCosts[a] <= remainingBudget) {
                double ratio = estimatedRewards[a] / Math.max(1e-6, armCosts[a]);
                if (ratio > bestRatio) {
                    bestRatio = ratio;
                    best = a;
                }
            }
        }
        if (best >= 0) {
            remainingBudget -= armCosts[best];
        }
        return best;
    }

    public double remainingBudget() { return remainingBudget; }
    public boolean canPullAny() {
        for (double c : armCosts) if (c <= remainingBudget) return true;
        return false;
    }
}
