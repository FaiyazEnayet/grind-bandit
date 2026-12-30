package com.grindbandit.ope;

import java.util.Map;

/**
 * Immutable summary returned by each off-policy value estimator, matching
 * {@code ope_estimators._summarize} plus optional estimator-specific fields.
 */
public record EstimatorResult(
        double value,
        Double standardError,
        Double mcBound,
        Double ci95Low,
        Double ci95High,
        double confidenceLevel,
        Double propensityClip,
        int clippedRows,
        int nRows,
        String estimand,
        Map<String, Object> extra) {

    public EstimatorResult {
        extra = extra == null ? Map.of() : Map.copyOf(extra);
    }

    public boolean hasConfidenceInterval() {
        return ci95Low != null && ci95High != null;
    }
}
