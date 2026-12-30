package com.grindbandit.policies;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Classic UCB1 non-contextual multi-armed bandit baseline tracking per-problem
 * pull counts and empirical mean rewards.
 */
public final class Ucb1Policy implements BanditPolicy {

    private final double explorationFactor;
    private final Map<Integer, Integer> counts = new HashMap<>();
    private final Map<Integer, Double> rewardSums = new HashMap<>();
    private int totalPulls = 0;

    public Ucb1Policy() {
        this(Math.sqrt(2.0));
    }

    public Ucb1Policy(double explorationFactor) {
        this.explorationFactor = MathGuards.requireNonNegative(explorationFactor, "explorationFactor");
    }

    @Override
    public String name() {
        return "ucb1";
    }

    public double score(int problemId) {
        int n = counts.getOrDefault(problemId, 0);
        if (n == 0) {
            return Double.POSITIVE_INFINITY;
        }
        double mean = rewardSums.getOrDefault(problemId, 0.0) / n;
        double bonus = explorationFactor * Math.sqrt(Math.log(Math.max(1, totalPulls)) / n);
        return mean + bonus;
    }

    public int count(int problemId) {
        return counts.getOrDefault(problemId, 0);
    }

    public int totalPulls() {
        return totalPulls;
    }

    @Override
    public Problem select(
            List<Problem> candidates,
            BanditState state,
            double nowSeconds,
            double budgetMinutes,
            long seed) {
        if (candidates == null || candidates.isEmpty()) {
            return null;
        }
        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();
        Problem best = ordered.get(0);
        double bestScore = score(best.id());
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = score(p.id());
            if (s > bestScore) {
                bestScore = s;
                best = p;
            }
        }
        return best;
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        MathGuards.requireFinite(reward, "reward");
        counts.merge(problemId, 1, Integer::sum);
        rewardSums.merge(problemId, reward, Double::sum);
        totalPulls++;
    }

    @Override
    public void reset() {
        counts.clear();
        rewardSums.clear();
        totalPulls = 0;
    }
}
