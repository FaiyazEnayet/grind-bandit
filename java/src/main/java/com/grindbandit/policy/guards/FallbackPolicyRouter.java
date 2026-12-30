package com.grindbandit.policy.guards;

/**
 * Circuit-breaking policy router that falls back to a safe baseline action
 * distribution whenever primary policy scores fail health checks.
 */
public final class FallbackPolicyRouter {

    private final SafetyConstraintGuard guard;
    private final int failureThreshold;
    private int consecutiveFailures;
    private int fallbackCount;
    private int primaryCount;

    public FallbackPolicyRouter(SafetyConstraintGuard guard, int failureThreshold) {
        this.guard = guard;
        this.failureThreshold = Math.max(1, failureThreshold);
    }

    public double[] route(double[] primaryProbs, double[] fallbackProbs) {
        if (consecutiveFailures >= failureThreshold) {
            fallbackCount++;
            return guard.enforce(fallbackProbs);
        }
        if (guard.isValid(primaryProbs)) {
            consecutiveFailures = 0;
            primaryCount++;
            return primaryProbs.clone();
        }
        consecutiveFailures++;
        fallbackCount++;
        return guard.enforce(fallbackProbs);
    }

    public void resetCircuit() {
        consecutiveFailures = 0;
    }

    public boolean isCircuitOpen() {
        return consecutiveFailures >= failureThreshold;
    }

    public double fallbackRate() {
        int total = primaryCount + fallbackCount;
        return total > 0 ? (double) fallbackCount / total : 0.0;
    }
}
