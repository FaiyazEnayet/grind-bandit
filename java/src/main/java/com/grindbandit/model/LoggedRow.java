package com.grindbandit.model;

/**
 * Single logged observation for context-free off-policy evaluation matching
 * the schema consumed by {@code ope_diagnostics.diagnose} and
 * {@code ope_estimators}.
 *
 * <p>Nullable numeric fields ({@code reward}, {@code exposureTs},
 * {@code outcomeTs}, {@code loggingProbabilitySe},
 * {@code loggingProbabilitySamples}) are intentionally preserved so the
 * diagnostics gate can record missingness as named reasons rather than
 * throwing or silently coercing.
 */
public record LoggedRow(
        String attemptId,
        String recommendationId,
        String action,
        double loggingProbability,
        double targetProbability,
        Double reward,
        Double exposureTs,
        Double outcomeTs,
        Double loggingProbabilitySe,
        Integer loggingProbabilitySamples) {

    public LoggedRow(
            String attemptId,
            String recommendationId,
            String action,
            double loggingProbability,
            double targetProbability,
            Double reward,
            Double exposureTs,
            Double outcomeTs) {
        this(attemptId, recommendationId, action, loggingProbability, targetProbability,
                reward, exposureTs, outcomeTs, null, null);
    }

    public boolean hasObservedReward() {
        return reward != null;
    }

    public double importanceWeight() {
        return targetProbability / loggingProbability;
    }

    public double clippedImportanceWeight(double propensityClip) {
        double mu = Math.max(loggingProbability, propensityClip);
        return targetProbability / mu;
    }
}
