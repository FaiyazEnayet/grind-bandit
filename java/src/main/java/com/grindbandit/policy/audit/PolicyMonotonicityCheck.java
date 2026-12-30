package com.grindbandit.policy.audit;

/**
 * Verifies whether a policy assigns monotonically non-decreasing probability
 * to an action as a target scalar feature (e.g., expected reward) increases.
 */
public final class PolicyMonotonicityCheck {

    public static final class Result {
        public final int violations;
        public final int totalPairs;
        public final double complianceRate;

        public Result(int violations, int totalPairs) {
            this.violations = violations;
            this.totalPairs = totalPairs;
            this.complianceRate = totalPairs == 0 ? 1.0 : 1.0 - (double) violations / totalPairs;
        }
    }

    private PolicyMonotonicityCheck() {}

    public static Result checkNonDecreasing(double[] scores, double[] actionProbs, double tolerance) {
        int n = Math.min(scores.length, actionProbs.length);
        int violations = 0;
        int pairs = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (scores[i] < scores[j] - tolerance) {
                    pairs++;
                    if (actionProbs[i] > actionProbs[j] + tolerance) {
                        violations++;
                    }
                }
            }
        }
        return new Result(violations, pairs);
    }
}
