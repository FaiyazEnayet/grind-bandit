package com.grindbandit.experiment;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Multi-seed bandit experiment runner collecting cumulative reward, cumulative
 * regret, and final policy accuracy statistics.
 */
public final class BanditExperimentRunner {

    public interface ArmPolicy {
        int selectArm(int step, Random rng);
        void update(int arm, double reward);
        String name();
    }

    public static final class RunSummary {
        public final String policyName;
        public final int seeds;
        public final int horizon;
        public final double meanFinalReward;
        public final double meanFinalRegret;
        public final double stdFinalRegret;
        public final double[] meanCumulativeRegret;

        public RunSummary(
                String policyName,
                int seeds,
                int horizon,
                double meanFinalReward,
                double meanFinalRegret,
                double stdFinalRegret,
                double[] meanCumulativeRegret) {
            this.policyName = policyName;
            this.seeds = seeds;
            this.horizon = horizon;
            this.meanFinalReward = meanFinalReward;
            this.meanFinalRegret = meanFinalRegret;
            this.stdFinalRegret = stdFinalRegret;
            this.meanCumulativeRegret = meanCumulativeRegret;
        }
    }

    @FunctionalInterface
    public interface PolicyFactory {
        ArmPolicy create(int numArms, long seed);
    }

    private BanditExperimentRunner() {}

    public static RunSummary runBernoulli(
            double[] armMeans,
            PolicyFactory factory,
            int horizon,
            int numSeeds,
            long baseSeed) {
        double bestMean = Double.NEGATIVE_INFINITY;
        for (double m : armMeans) {
            if (m > bestMean) bestMean = m;
        }

        double[] cumRegretSum = new double[horizon];
        double[] finalRegrets = new double[numSeeds];
        double finalRewardSum = 0.0;
        String name = "";

        for (int s = 0; s < numSeeds; s++) {
            long seed = baseSeed + s * 7919L;
            Random envRng = new Random(seed ^ 0x5DEECE66DL);
            Random policyRng = new Random(seed);
            ArmPolicy policy = factory.create(armMeans.length, seed);
            name = policy.name();

            double totalReward = 0.0;
            double totalRegret = 0.0;
            for (int t = 0; t < horizon; t++) {
                int arm = policy.selectArm(t, policyRng);
                double p = armMeans[arm];
                double reward = envRng.nextDouble() < p ? 1.0 : 0.0;
                policy.update(arm, reward);
                totalReward += reward;
                totalRegret += (bestMean - p);
                cumRegretSum[t] += totalRegret;
            }
            finalRewardSum += totalReward;
            finalRegrets[s] = totalRegret;
        }

        double[] meanCumRegret = new double[horizon];
        for (int t = 0; t < horizon; t++) {
            meanCumRegret[t] = cumRegretSum[t] / numSeeds;
        }
        double meanReg = 0.0;
        for (double r : finalRegrets) meanReg += r;
        meanReg /= numSeeds;
        double var = 0.0;
        if (numSeeds > 1) {
            for (double r : finalRegrets) {
                double d = r - meanReg;
                var += d * d;
            }
            var /= (numSeeds - 1);
        }
        return new RunSummary(name, numSeeds, horizon, finalRewardSum / numSeeds, meanReg, Math.sqrt(var), meanCumRegret);
    }

    public static List<RunSummary> comparePolicies(
            double[] armMeans, List<PolicyFactory> factories, int horizon, int numSeeds, long baseSeed) {
        List<RunSummary> out = new ArrayList<>();
        for (PolicyFactory f : factories) {
            out.add(runBernoulli(armMeans, f, horizon, numSeeds, baseSeed));
        }
        return out;
    }
}
