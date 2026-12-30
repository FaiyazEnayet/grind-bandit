package com.grindbandit.sim;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.EligibilityPolicy;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.AttemptRecord;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.List;

/**
 * Deterministic multi-step simulation harness evaluating any {@link BanditPolicy}
 * against a {@link StudentSimulator} while tracking cumulative reward, regret,
 * solve rate, topic mastery, and budget adherence.
 */
public final class SimulationRunner {

    public record StepTrace(
            int step,
            int problemId,
            String difficulty,
            boolean solved,
            double reward,
            double regret,
            double durationMinutes,
            double cumulativeReward,
            double cumulativeRegret) {
    }

    public record SimulationResult(
            String policyName,
            long seed,
            int steps,
            int skippedSteps,
            double totalReward,
            double meanReward,
            double cumulativeRegret,
            double solveRate,
            double totalMinutes,
            double meanFinalTrueSkill,
            double meanFinalEstimatedMastery,
            double budgetOverrunFraction,
            List<StepTrace> trace) {
    }

    private SimulationRunner() {
    }

    public static SimulationResult run(
            BanditPolicy policy,
            List<Problem> bank,
            LearnerProfile initialProfile,
            int steps,
            double budgetMinutes,
            double daysPerStep,
            long seed,
            boolean recordTrace) {
        MathGuards.requireNonNull(policy, "policy");
        MathGuards.requireNonEmpty(bank, "bank");
        MathGuards.requireNonNull(initialProfile, "initialProfile");
        MathGuards.requirePositiveInt(steps, "steps");
        MathGuards.requirePositive(budgetMinutes, "budgetMinutes");
        MathGuards.requireNonNegative(daysPerStep, "daysPerStep");

        policy.reset();
        BanditState state = new BanditState();
        StudentSimulator env = new StudentSimulator(initialProfile.copy());
        double now = 1_700_000_000.0;

        double totalReward = 0.0;
        double cumRegret = 0.0;
        double totalMinutes = 0.0;
        int solvedCount = 0;
        int executedSteps = 0;
        int skippedSteps = 0;
        int overruns = 0;
        List<StepTrace> trace = recordTrace ? new java.util.ArrayList<>(steps) : List.of();

        for (int t = 0; t < steps; t++) {
            now += daysPerStep * MasteryModel.SECONDS_PER_DAY;
            List<Problem> eligible = EligibilityPolicy.filterEligible(bank, state, now);
            if (eligible.isEmpty()) {
                eligible = bank;
            }
            Problem chosen = policy.select(eligible, state, now, budgetMinutes, seed + t * 31L);
            if (chosen == null) {
                skippedSteps++;
                continue;
            }
            double oracleReward = env.oracleBestReward(eligible);
            double[] ctx = ContextExtractor.extractV2(chosen, state, now);
            BanditEnvironment.StepOutcome outcome = env.step(chosen, daysPerStep, seed + t * 97L + 7L);

            double masteryReward = MasteryModel.computeMasteryReward(
                    state, chosen.topics(), outcome.solved(), now);
            MasteryModel.update(state, chosen.topics(), outcome.solved(), now);
            state.problem(chosen.id()).recordAttempt(outcome.solved(), now);
            state.appendLog(new AttemptRecord(
                    "sim-" + seed + "-" + t,
                    chosen.id(),
                    chosen.difficulty(),
                    chosen.topics(),
                    outcome.solved(),
                    now,
                    outcome.durationMinutes(),
                    "rec-" + seed + "-" + t));
            state.posterior().observe(ctx, masteryReward);
            policy.observe(chosen.id(), ctx, outcome.reward());

            double regret = Math.max(0.0, oracleReward - outcome.oracleExpectedReward());
            totalReward += outcome.reward();
            cumRegret += regret;
            totalMinutes += outcome.durationMinutes();
            if (outcome.solved()) {
                solvedCount++;
            }
            if (outcome.durationMinutes() > budgetMinutes) {
                overruns++;
            }
            executedSteps++;

            if (recordTrace) {
                trace.add(new StepTrace(
                        t, chosen.id(), chosen.difficulty().label(), outcome.solved(),
                        outcome.reward(), regret, outcome.durationMinutes(),
                        totalReward, cumRegret));
            }
        }

        double meanReward = executedSteps == 0 ? 0.0 : totalReward / executedSteps;
        double solveRate = executedSteps == 0 ? 0.0 : (double) solvedCount / executedSteps;
        double overrunFrac = executedSteps == 0 ? 0.0 : (double) overruns / executedSteps;
        double meanEstMastery = state.topics().isEmpty()
                ? 0.5
                : MasteryModel.masteryMap(state, now).values().stream()
                        .mapToDouble(Double::doubleValue).average().orElse(0.5);

        return new SimulationResult(
                policy.name(),
                seed,
                executedSteps,
                skippedSteps,
                totalReward,
                meanReward,
                cumRegret,
                solveRate,
                totalMinutes,
                env.averageTrueSkill(),
                meanEstMastery,
                overrunFrac,
                trace);
    }
}
