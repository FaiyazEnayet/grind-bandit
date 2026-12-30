package com.grindbandit.curriculum;

/**
 * Decides whether to trigger progressive hints based on elapsed solve time,
 * repeated incorrect attempts, and estimated probability of independent solve.
 */
public final class AdaptiveHintScheduler {

    public enum HintAction {
        NONE,
        SUBTLE_NUDGE,
        CONCEPT_REMINDER,
        STEP_BY_STEP
    }

    private final double nudgeTimeRatio;
    private final double conceptTimeRatio;
    private final int maxAttemptsBeforeFullHint;

    public AdaptiveHintScheduler(
            double nudgeTimeRatio, double conceptTimeRatio, int maxAttemptsBeforeFullHint) {
        this.nudgeTimeRatio = nudgeTimeRatio;
        this.conceptTimeRatio = conceptTimeRatio;
        this.maxAttemptsBeforeFullHint = maxAttemptsBeforeFullHint;
    }

    public static AdaptiveHintScheduler defaults() {
        return new AdaptiveHintScheduler(0.75, 1.35, 3);
    }

    public HintAction decide(double elapsedSeconds, double expectedSeconds, int failedAttempts, double pSolve) {
        if (failedAttempts >= maxAttemptsBeforeFullHint || pSolve < 0.15) {
            return HintAction.STEP_BY_STEP;
        }
        double ratio = expectedSeconds > 1e-6 ? elapsedSeconds / expectedSeconds : 1.0;
        if (failedAttempts >= 2 || ratio >= conceptTimeRatio) {
            return HintAction.CONCEPT_REMINDER;
        }
        if (failedAttempts == 1 || ratio >= nudgeTimeRatio) {
            return HintAction.SUBTLE_NUDGE;
        }
        return HintAction.NONE;
    }
}
