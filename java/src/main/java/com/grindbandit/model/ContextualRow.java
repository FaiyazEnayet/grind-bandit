package com.grindbandit.model;

import java.util.List;

/**
 * Full contextual logged row matching {@code ope_policy_learning.contextual_rows}.
 */
public record ContextualRow(
        String attemptId,
        String recommendationId,
        String clusterId,
        String action,
        List<ContextualCandidate> candidates,
        Double reward,
        Double contextTs,
        Double exposureTs,
        Double outcomeTs,
        Integer loggingProbabilitySamples,
        Double loggingProbabilitySe,
        String featureVersion,
        List<String> featureNames) {

    public ContextualRow {
        candidates = candidates == null ? null : List.copyOf(candidates);
        featureNames = featureNames == null ? null : List.copyOf(featureNames);
    }

    public String effectiveCluster() {
        return (clusterId != null && !clusterId.isBlank()) ? clusterId : attemptId;
    }

    public ContextualCandidate chosenCandidate() {
        if (candidates == null || action == null) {
            return null;
        }
        for (ContextualCandidate c : candidates) {
            if (action.equals(c.action())) {
                return c;
            }
        }
        return null;
    }
}
