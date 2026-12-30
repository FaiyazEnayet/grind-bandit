package com.grindbandit.sim.synthetic;

import java.util.Random;

/**
 * Produces deterministic offline bandit replay datasets with ground-truth
 * expected rewards, logged propensities, and target policy distributions.
 */
public final class LogDatasetGenerator {

    public static final class Dataset {
        public final double[][] contexts;
        public final int[] actions;
        public final double[] rewards;
        public final double[] loggedProbs;
        public final double[][] behaviorProbs;
        public final double[][] targetProbs;
        public final double[][] trueExpectedRewards;
        public final double trueTargetValue;

        public Dataset(double[][] contexts, int[] actions, double[] rewards,
                       double[] loggedProbs, double[][] behaviorProbs,
                       double[][] targetProbs, double[][] trueExpectedRewards,
                       double trueTargetValue) {
            this.contexts = contexts;
            this.actions = actions;
            this.rewards = rewards;
            this.loggedProbs = loggedProbs;
            this.behaviorProbs = behaviorProbs;
            this.targetProbs = targetProbs;
            this.trueExpectedRewards = trueExpectedRewards;
            this.trueTargetValue = trueTargetValue;
        }
    }

    private LogDatasetGenerator() {}

    public static Dataset generate(int n, int numActions, int dim, double epsilonBehavior,
                                   double epsilonTarget, long seed) {
        Random rng = new Random(seed);
        ContextualRewardGenerator gen = new ContextualRewardGenerator(
                ContextualRewardGenerator.Surface.LINEAR, numActions, dim, seed + 17L);

        double[][] contexts = new double[n][dim];
        int[] actions = new int[n];
        double[] rewards = new double[n];
        double[] loggedProbs = new double[n];
        double[][] bProbs = new double[n][numActions];
        double[][] tProbs = new double[n][numActions];
        double[][] trueExp = new double[n][numActions];
        double trueValueSum = 0.0;

        for (int i = 0; i < n; i++) {
            for (int d = 0; d < dim; d++) contexts[i][d] = rng.nextGaussian();
            int bestArm = 0;
            double bestP = -1.0;
            for (int a = 0; a < numActions; a++) {
                double p = 1.0 / (1.0 + Math.exp(-gen.expectedReward(contexts[i], a)));
                trueExp[i][a] = p;
                if (p > bestP) {
                    bestP = p;
                    bestArm = a;
                }
            }
            for (int a = 0; a < numActions; a++) {
                bProbs[i][a] = epsilonBehavior / numActions + (a == bestArm ? 1.0 - epsilonBehavior : 0.0);
                tProbs[i][a] = epsilonTarget / numActions + (a == bestArm ? 1.0 - epsilonTarget : 0.0);
                trueValueSum += tProbs[i][a] * trueExp[i][a];
            }
            int chosen = sampleCategorical(bProbs[i], rng);
            actions[i] = chosen;
            loggedProbs[i] = bProbs[i][chosen];
            rewards[i] = rng.nextDouble() < trueExp[i][chosen] ? 1.0 : 0.0;
        }
        return new Dataset(contexts, actions, rewards, loggedProbs, bProbs, tProbs, trueExp, trueValueSum / n);
    }

    private static int sampleCategorical(double[] probs, Random rng) {
        double u = rng.nextDouble();
        double cdf = 0.0;
        for (int i = 0; i < probs.length; i++) {
            cdf += probs[i];
            if (u <= cdf) return i;
        }
        return probs.length - 1;
    }
}
