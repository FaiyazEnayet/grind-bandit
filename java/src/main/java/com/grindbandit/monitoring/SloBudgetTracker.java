package com.grindbandit.monitoring;

/**
 * Tracks Service Level Objective (SLO) error-budget burn rate and remaining
 * error allowance for live bandit serving endpoints.
 */
public final class SloBudgetTracker {

    private final double targetSuccessRate;
    private long totalEvents;
    private long failedEvents;

    public SloBudgetTracker(double targetSuccessRate) {
        if (targetSuccessRate <= 0.0 || targetSuccessRate >= 1.0) {
            throw new IllegalArgumentException("targetSuccessRate must lie in (0, 1)");
        }
        this.targetSuccessRate = targetSuccessRate;
    }

    public void record(boolean success) {
        totalEvents++;
        if (!success) failedEvents++;
    }

    public double observedSuccessRate() {
        return totalEvents == 0 ? 1.0 : (double) (totalEvents - failedEvents) / totalEvents;
    }

    public double burnRate() {
        double allowedError = 1.0 - targetSuccessRate;
        if (totalEvents == 0) return 0.0;
        double observedError = (double) failedEvents / totalEvents;
        return observedError / allowedError;
    }

    public double remainingBudgetFraction() {
        if (totalEvents == 0) return 1.0;
        double allowed = totalEvents * (1.0 - targetSuccessRate);
        return Math.max(0.0, (allowed - failedEvents) / allowed);
    }

    public boolean isBudgetExhausted() {
        return remainingBudgetFraction() <= 0.0;
    }
}
