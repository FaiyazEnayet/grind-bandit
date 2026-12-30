package com.grindbandit.simulation;

import java.util.Random;

/**
 * Generates synthetic learner cohorts with correlated latent ability,
 * engagement decay, and heterogeneous treatment sensitivity.
 */
public final class CohortSimulator {

    public static final class LearnerProfile {
        public final int learnerId;
        public final double latentAbility;
        public final double churnHazard;
        public final double treatmentSensitivity;
        public final String segment;

        public LearnerProfile(
                int learnerId,
                double latentAbility,
                double churnHazard,
                double treatmentSensitivity,
                String segment) {
            this.learnerId = learnerId;
            this.latentAbility = latentAbility;
            this.churnHazard = churnHazard;
            this.treatmentSensitivity = treatmentSensitivity;
            this.segment = segment;
        }
    }

    private CohortSimulator() {}

    public static LearnerProfile[] generateCohort(int size, long seed) {
        Random rng = new Random(seed);
        String[] segments = {"novice", "intermediate", "advanced"};
        LearnerProfile[] profiles = new LearnerProfile[size];

        for (int i = 0; i < size; i++) {
            double ability = rng.nextGaussian();
            String seg;
            if (ability < -0.45) seg = segments[0];
            else if (ability < 0.45) seg = segments[1];
            else seg = segments[2];

            double churn = clamp(0.12 - 0.03 * ability + 0.04 * rng.nextDouble(), 0.02, 0.45);
            double sensitivity = 0.08 + 0.06 * Math.tanh(-ability) + 0.03 * rng.nextGaussian();
            profiles[i] = new LearnerProfile(i, ability, churn, sensitivity, seg);
        }
        return profiles;
    }

    public static double simulateRetentionProbability(
            LearnerProfile learner, int weekIndex, boolean treated) {
        double base = Math.exp(-learner.churnHazard * weekIndex);
        double lift = treated ? Math.max(-0.05, learner.treatmentSensitivity) : 0.0;
        return clamp(base + lift * (1.0 - base * 0.5), 0.0, 1.0);
    }

    private static double clamp(double v, double lo, double hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
