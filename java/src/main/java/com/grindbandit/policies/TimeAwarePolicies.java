package com.grindbandit.policies;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.EligibilityPolicy;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.AttemptRecord;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.CandidateFeatures;
import com.grindbandit.model.Difficulty;
import com.grindbandit.model.Problem;
import com.grindbandit.model.ProblemState;
import com.grindbandit.model.TopicState;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Budget-aware candidate features and shadow policies matching
 * {@code grindbandit.policies.time_aware} under {@code policy-v1}.
 */
public final class TimeAwarePolicies {

    public static final double LAMBDA_COST = 0.01;
    public static final double INTERVAL_CAP_DAYS = 30.0;

    private TimeAwarePolicies() {
    }

    /**
     * Leave-one-problem-out mean observed minutes for the problem's difficulty,
     * falling back to {@link Difficulty#priorMinutes()} when no other attempt exists.
     */
    public static double expectedMinutes(Problem problem, List<AttemptRecord> attempts) {
        MathGuards.requireNonNull(problem, "problem");
        double sum = 0.0;
        int count = 0;
        if (attempts != null) {
            for (AttemptRecord a : attempts) {
                if (a.difficulty() == problem.difficulty()
                        && a.problemId() != problem.id()
                        && a.minutes() != null) {
                    sum += a.minutes();
                    count++;
                }
            }
        }
        return count > 0 ? sum / count : problem.difficulty().priorMinutes();
    }

    public static double novelty(Problem problem, BanditState state) {
        MathGuards.requireNonNull(problem, "problem");
        MathGuards.requireNonNull(state, "state");
        ProblemState ps = state.getProblemIfPresent(problem.id());
        if (ps != null && ps.lastTs() != null) {
            return 0.0;
        }
        for (AttemptRecord a : state.log()) {
            if (a.problemId() == problem.id()) {
                return 0.0;
            }
        }
        return 1.0;
    }

    public static double intervalDays(Problem problem, BanditState state, double nowSeconds) {
        Map<String, Double> tm = MasteryModel.masteryMap(state, nowSeconds);
        String weak = ContextExtractor.weakestTopic(problem, tm);
        TopicState ts = state.getTopicIfPresent(weak);
        if (ts == null || ts.lastTs() == null) {
            return INTERVAL_CAP_DAYS;
        }
        double days = (nowSeconds - ts.lastTs()) / MasteryModel.SECONDS_PER_DAY;
        return MathGuards.clamp(days, 0.0, INTERVAL_CAP_DAYS);
    }

    public static CandidateFeatures candidateFeatures(
            Problem problem, BanditState state, double nowSeconds, double budgetMinutes) {
        double expected = expectedMinutes(problem, state.log());
        return new CandidateFeatures(
                PolicyRegistry.POLICY_VERSION,
                budgetMinutes,
                expected,
                problem.difficulty().numericValue(),
                novelty(problem, state),
                intervalDays(problem, state, nowSeconds),
                budgetMinutes - expected);
    }

    public static double utility(double predictedBenefit, double expectedMinutesValue, double lambdaCost) {
        return predictedBenefit - lambdaCost * expectedMinutesValue;
    }

    public static double utility(double predictedBenefit, double expectedMinutesValue) {
        return utility(predictedBenefit, expectedMinutesValue, LAMBDA_COST);
    }

    public static Problem pick(
            String policyName,
            List<Problem> candidates,
            BanditState state,
            double nowSeconds,
            double budgetMinutes,
            long seed) {
        if (candidates == null || candidates.isEmpty()) {
            return null;
        }
        return switch (policyName) {
            case "lints" -> new LinearThompsonPolicy().select(candidates, state, nowSeconds, budgetMinutes, seed);
            case "shortest_duration" -> pickShortestDuration(candidates, state);
            case "weakest_topic" -> pickWeakestTopic(candidates, state, nowSeconds);
            case "due_first" -> pickDueFirst(candidates, state, nowSeconds);
            case "cost_aware_lints" -> pickCostAwareLints(candidates, state, nowSeconds, seed, LAMBDA_COST);
            case "constrained_lints" -> pickConstrainedLints(candidates, state, nowSeconds, budgetMinutes, seed);
            default -> throw new IllegalArgumentException("Unknown policy: " + policyName);
        };
    }

    public static BanditPolicy asPolicy(String policyName) {
        PolicyRegistry.get(policyName);
        return new BanditPolicy() {
            @Override
            public String name() {
                return policyName;
            }

            @Override
            public Problem select(
                    List<Problem> candidates,
                    BanditState state,
                    double nowSeconds,
                    double budgetMinutes,
                    long seed) {
                return pick(policyName, candidates, state, nowSeconds, budgetMinutes, seed);
            }
        };
    }

    private static Problem pickShortestDuration(List<Problem> candidates, BanditState state) {
        List<AttemptRecord> attempts = state.log();
        return candidates.stream()
                .min(Comparator.comparingDouble((Problem p) -> expectedMinutes(p, attempts))
                        .thenComparingInt(Problem::id))
                .orElse(null);
    }

    private static Problem pickWeakestTopic(List<Problem> candidates, BanditState state, double nowSeconds) {
        Map<String, Double> snapshot = MasteryModel.masteryMap(state, nowSeconds);
        return candidates.stream()
                .min(Comparator.comparingDouble((Problem p) -> {
                    double minM = Double.POSITIVE_INFINITY;
                    for (String t : p.topics()) {
                        minM = Math.min(minM, snapshot.getOrDefault(t, 0.5));
                    }
                    return -(1.0 - minM);
                }).thenComparingInt(Problem::id))
                .orElse(null);
    }

    private static Problem pickDueFirst(List<Problem> candidates, BanditState state, double nowSeconds) {
        return candidates.stream()
                .min(Comparator.comparingInt((Problem p) ->
                        EligibilityPolicy.isDueReview(p, state, nowSeconds) ? 0 : 1)
                        .thenComparingDouble(p -> -intervalDays(p, state, nowSeconds))
                        .thenComparingInt(Problem::id))
                .orElse(null);
    }

    private static Problem pickCostAwareLints(
            List<Problem> candidates, BanditState state, double nowSeconds, long seed, double lambdaCost) {
        DeterministicRng rng = new DeterministicRng(seed);
        double[] theta = rng.nextMultivariateNormal(state.posterior().mean(), state.posterior().covariance());
        Map<String, Double> snapshot = MasteryModel.masteryMap(state, nowSeconds);
        List<AttemptRecord> attempts = state.log();
        return candidates.stream()
                .min(Comparator.comparingDouble((Problem p) -> {
                    double predicted = VectorOps.dot(
                            theta, ContextExtractor.extractV2(p, state, nowSeconds, snapshot));
                    return -utility(predicted, expectedMinutes(p, attempts), lambdaCost);
                }).thenComparingInt(Problem::id))
                .orElse(null);
    }

    private static Problem pickConstrainedLints(
            List<Problem> candidates, BanditState state, double nowSeconds, double budgetMinutes, long seed) {
        List<AttemptRecord> attempts = state.log();
        List<Problem> fitting = new ArrayList<>();
        for (Problem p : candidates) {
            if (expectedMinutes(p, attempts) <= budgetMinutes) {
                fitting.add(p);
            }
        }
        if (fitting.isEmpty()) {
            return null;
        }
        return new LinearThompsonPolicy().select(fitting, state, nowSeconds, budgetMinutes, seed);
    }
}
