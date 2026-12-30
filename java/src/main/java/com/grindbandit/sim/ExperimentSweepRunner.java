package com.grindbandit.sim;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import com.grindbandit.policies.EpsilonGreedyPolicy;
import com.grindbandit.policies.LinUcbPolicy;
import com.grindbandit.policies.LinearThompsonPolicy;
import com.grindbandit.policies.TimeAwarePolicies;
import com.grindbandit.policies.Ucb1Policy;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

/**
 * Multi-seed, multi-policy experiment sweep runner producing aggregated
 * reward, regret, solve rate, and runtime metrics across the policy suite.
 */
public final class ExperimentSweepRunner {

    public record PolicyAggregate(
            String policyName,
            int nSeeds,
            double meanTotalReward,
            Double rewardSe,
            double meanCumulativeRegret,
            Double regretSe,
            double meanSolveRate,
            double meanFinalTrueSkill,
            double meanBudgetOverrunFraction,
            double elapsedMillis) {
    }

    public record SweepConfig(
            int bankSize,
            int stepsPerRun,
            int numSeeds,
            double budgetMinutes,
            double daysPerStep,
            long baseSeed) {

        public SweepConfig {
            MathGuards.requirePositiveInt(bankSize, "bankSize");
            MathGuards.requirePositiveInt(stepsPerRun, "stepsPerRun");
            MathGuards.requirePositiveInt(numSeeds, "numSeeds");
            MathGuards.requirePositive(budgetMinutes, "budgetMinutes");
            MathGuards.requireNonNegative(daysPerStep, "daysPerStep");
        }
    }

    private ExperimentSweepRunner() {
    }

    public static List<Supplier<BanditPolicy>> defaultPolicySuite() {
        return List.of(
                LinearThompsonPolicy::new,
                () -> new LinUcbPolicy(0.6),
                () -> new EpsilonGreedyPolicy(0.15, 0.02, 0.05),
                Ucb1Policy::new,
                () -> TimeAwarePolicies.asPolicy("weakest_topic"),
                () -> TimeAwarePolicies.asPolicy("shortest_duration"),
                () -> TimeAwarePolicies.asPolicy("due_first"),
                () -> TimeAwarePolicies.asPolicy("cost_aware_lints"),
                () -> TimeAwarePolicies.asPolicy("constrained_lints"));
    }

    public static List<PolicyAggregate> runSweep(
            SweepConfig config, List<Supplier<BanditPolicy>> policyFactories) {
        MathGuards.requireNonNull(config, "config");
        MathGuards.requireNonEmpty(policyFactories, "policyFactories");

        List<Problem> bank = SyntheticProblemBank.generate(config.bankSize(), config.baseSeed());
        List<PolicyAggregate> results = new ArrayList<>(policyFactories.size());

        for (Supplier<BanditPolicy> factory : policyFactories) {
            double[] rewards = new double[config.numSeeds()];
            double[] regrets = new double[config.numSeeds()];
            double solveSum = 0.0;
            double skillSum = 0.0;
            double overrunSum = 0.0;
            String policyName = null;

            long t0 = System.nanoTime();
            for (int s = 0; s < config.numSeeds(); s++) {
                long seed = config.baseSeed() + (s + 1L) * 10_007L;
                BanditPolicy policy = factory.get();
                policyName = policy.name();
                LearnerProfile profile = LearnerProfile.sample(
                        "learner-" + s, SyntheticProblemBank.DEFAULT_TOPICS, seed + 503L);
                SimulationRunner.SimulationResult res = SimulationRunner.run(
                        policy, bank, profile, config.stepsPerRun(),
                        config.budgetMinutes(), config.daysPerStep(), seed, false);
                rewards[s] = res.totalReward();
                regrets[s] = res.cumulativeRegret();
                solveSum += res.solveRate();
                skillSum += res.meanFinalTrueSkill();
                overrunSum += res.budgetOverrunFraction();
            }
            double elapsedMs = (System.nanoTime() - t0) / 1_000_000.0;
            var rStats = DescriptiveStats.meanAndSe(rewards);
            var regStats = DescriptiveStats.meanAndSe(regrets);

            results.add(new PolicyAggregate(
                    policyName,
                    config.numSeeds(),
                    rStats.mean(),
                    rStats.standardError(),
                    regStats.mean(),
                    regStats.standardError(),
                    solveSum / config.numSeeds(),
                    skillSum / config.numSeeds(),
                    overrunSum / config.numSeeds(),
                    elapsedMs));
        }
        return results;
    }

    public static List<PolicyAggregate> runDefaultSweep(SweepConfig config) {
        return runSweep(config, defaultPolicySuite());
    }
}
