package com.grindbandit.privacy;

/**
 * Tracks cumulative (epsilon, delta) differential privacy budget consumption
 * using basic sequential composition.
 */
public final class PrivacyBudgetAccountant {

    private final double maxEpsilon;
    private final double maxDelta;
    private double spentEpsilon;
    private double spentDelta;
    private int queryCount;

    public PrivacyBudgetAccountant(double maxEpsilon, double maxDelta) {
        this.maxEpsilon = maxEpsilon;
        this.maxDelta = maxDelta;
    }

    public synchronized boolean consume(double epsilon, double delta) {
        if (spentEpsilon + epsilon <= maxEpsilon + 1e-12
                && spentDelta + delta <= maxDelta + 1e-12) {
            spentEpsilon += epsilon;
            spentDelta += delta;
            queryCount++;
            return true;
        }
        return false;
    }

    public synchronized double remainingEpsilon() {
        return Math.max(0.0, maxEpsilon - spentEpsilon);
    }

    public synchronized double remainingDelta() {
        return Math.max(0.0, maxDelta - spentDelta);
    }

    public synchronized int queryCount() {
        return queryCount;
    }
}
