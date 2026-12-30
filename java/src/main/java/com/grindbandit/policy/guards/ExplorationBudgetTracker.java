package com.grindbandit.policy.guards;

/**
 * Tracks remaining exploration budget across rolling experiment windows and
 * gates exploratory actions once the allowed regret or traffic cap is reached.
 */
public final class ExplorationBudgetTracker {

    private final double totalBudget;
    private double consumed;
    private int exploratoryActions;
    private int totalActions;

    public ExplorationBudgetTracker(double totalBudget) {
        if (totalBudget < 0.0) {
            throw new IllegalArgumentException("totalBudget must be non-negative");
        }
        this.totalBudget = totalBudget;
    }

    public synchronized boolean tryConsume(double cost) {
        totalActions++;
        if (cost <= 0.0) {
            return true;
        }
        if (consumed + cost <= totalBudget + 1e-12) {
            consumed += cost;
            exploratoryActions++;
            return true;
        }
        return false;
    }

    public synchronized double remaining() {
        return Math.max(0.0, totalBudget - consumed);
    }

    public synchronized double utilization() {
        return totalBudget > 0.0 ? Math.min(1.0, consumed / totalBudget) : 1.0;
    }

    public synchronized double explorationRate() {
        return totalActions > 0 ? (double) exploratoryActions / totalActions : 0.0;
    }

    public synchronized boolean isExhausted() {
        return remaining() <= 1e-12;
    }

    public synchronized void reset() {
        consumed = 0.0;
        exploratoryActions = 0;
        totalActions = 0;
    }
}
