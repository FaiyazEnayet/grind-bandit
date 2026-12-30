package com.grindbandit.policies.wrappers;

/**
 * Deterministic round-robin warmup schedule guaranteeing every arm receives
 * a minimum number of observations before handing off to an adaptive policy.
 */
public final class RoundRobinWarmup {

    private final int numActions;
    private final int pullsPerAction;
    private int totalPulls;

    public RoundRobinWarmup(int numActions, int pullsPerAction) {
        if (numActions < 1 || pullsPerAction < 0) {
            throw new IllegalArgumentException("Invalid warmup parameters");
        }
        this.numActions = numActions;
        this.pullsPerAction = pullsPerAction;
    }

    public boolean isWarmupComplete() {
        return totalPulls >= numActions * pullsPerAction;
    }

    public int nextWarmupAction() {
        if (isWarmupComplete()) {
            throw new IllegalStateException("Warmup phase is already complete");
        }
        int action = totalPulls % numActions;
        totalPulls++;
        return action;
    }

    public void recordExternalPull() {
        totalPulls++;
    }

    public double progress() {
        int target = numActions * pullsPerAction;
        return target == 0 ? 1.0 : Math.min(1.0, (double) totalPulls / target);
    }

    public int totalPulls() { return totalPulls; }
}
