package com.grindbandit.model;

import com.grindbandit.math.MathGuards;

/**
 * Versioned candidate feature bundle for time-aware shadow policies,
 * matching {@code time_aware.candidate_features} under {@code policy-v1}.
 */
public record CandidateFeatures(
        String policyVersion,
        double budgetMinutes,
        double expectedMinutes,
        double difficulty,
        double novelty,
        double intervalDays,
        double remainingMinutes) {

    public static final String POLICY_VERSION = "policy-v1";

    public CandidateFeatures {
        MathGuards.requireNonBlank(policyVersion, "policyVersion");
        MathGuards.requireFinite(budgetMinutes, "budgetMinutes");
        MathGuards.requirePositive(expectedMinutes, "expectedMinutes");
        MathGuards.requireProbability(difficulty, "difficulty");
        MathGuards.requireBinaryOutcome(novelty, "novelty");
        MathGuards.requireClosedInterval(intervalDays, 0.0, 30.0, "intervalDays");
        MathGuards.requireFinite(remainingMinutes, "remainingMinutes");
    }

    public boolean fitsBudget() {
        return remainingMinutes >= 0.0;
    }

    public double[] toVector() {
        return new double[] {
            budgetMinutes, expectedMinutes, difficulty, novelty, intervalDays, remainingMinutes
        };
    }
}
