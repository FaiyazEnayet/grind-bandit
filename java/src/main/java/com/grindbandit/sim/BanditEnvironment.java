package com.grindbandit.sim;

import com.grindbandit.model.Problem;

/**
 * Contextual bandit environment interface for reproducible learner simulations.
 */
public interface BanditEnvironment {

    record StepOutcome(
            boolean solved,
            double reward,
            double oracleExpectedReward,
            double durationMinutes,
            double instantRegret) {
    }

    double solveProbability(Problem problem);

    double expectedReward(Problem problem);

    StepOutcome step(Problem problem, double elapsedDays, long seed);

    double oracleBestReward(java.util.List<Problem> candidates);
}
