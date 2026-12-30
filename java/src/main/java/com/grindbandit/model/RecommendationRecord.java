package com.grindbandit.model;

import com.grindbandit.math.VectorOps;
import java.util.List;

/**
 * Self-contained recommendation record matching {@code bandit.build_recommendation}
 * and {@code ope_diagnostics} linkage requirements.
 */
public record RecommendationRecord(
        String id,
        double timestampSeconds,
        String featureVersion,
        List<String> featureNames,
        long drawSeed,
        long probabilitySeed,
        int probabilitySamples,
        int selectedProblemId,
        double[] sampledTheta,
        double[] posteriorMean,
        double[][] posteriorPrecision,
        List<CandidateEntry> candidates,
        boolean reviewMode,
        boolean isExploration,
        double winnerScoreSd) {

    public record CandidateEntry(
            int problemId,
            double[] context,
            double estimatedSelectionProbability,
            double selectionProbabilitySe,
            double sampledScore,
            String eligibilityClass,
            String eligibilityReason) {

        public CandidateEntry {
            context = context == null ? null : VectorOps.copy(context);
        }

        public double[] contextCopy() {
            return context == null ? null : VectorOps.copy(context);
        }
    }

    public RecommendationRecord {
        featureNames = featureNames == null ? null : List.copyOf(featureNames);
        sampledTheta = sampledTheta == null ? null : VectorOps.copy(sampledTheta);
        posteriorMean = posteriorMean == null ? null : VectorOps.copy(posteriorMean);
        candidates = candidates == null ? null : List.copyOf(candidates);
    }

    public Double recordedPropensityFor(int problemId) {
        if (candidates == null) {
            return null;
        }
        for (CandidateEntry c : candidates) {
            if (c.problemId() == problemId) {
                return c.estimatedSelectionProbability();
            }
        }
        return null;
    }
}
