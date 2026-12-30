package com.grindbandit.algorithms;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Successive Elimination (Even-Dar, Mannor, Mansour 2006) multi-armed bandit
 * policy maintaining active arm sets and eliminating clearly suboptimal arms
 * using Hoeffding confidence intervals.
 */
public final class SuccessiveEliminationPolicy implements BanditPolicy {

    private final double delta;
    private final double rewardMin;
    private final double rewardMax;
    private final Map<Integer, Integer> counts = new HashMap<>();
    private final Map<Integer, Double> rewardSums = new HashMap<>();
    private final Set<Integer> eliminated = new HashSet<>();
    private int round = 0;

    public SuccessiveEliminationPolicy(double delta, double rewardMin, double rewardMax) {
        this.delta = MathGuards.requireOpenInterval(delta, 0.0, 1.0, "delta");
        MathGuards.requireFinite(rewardMin, "rewardMin");
        MathGuards.requireFinite(rewardMax, "rewardMax");
        if (rewardMin >= rewardMax) {
            throw new IllegalArgumentException("rewardMin must be < rewardMax");
        }
        this.rewardMin = rewardMin;
        this.rewardMax = rewardMax;
    }

    public static SuccessiveEliminationPolicy defaultConfig() {
        return new SuccessiveEliminationPolicy(0.05, -1.0, 1.0);
    }

    @Override
    public String name() {
        return "successive_elimination";
    }

    public Set<Integer> eliminatedArms() {
        return Set.copyOf(eliminated);
    }

    public double empiricalMean(int problemId) {
        int n = counts.getOrDefault(problemId, 0);
        if (n == 0) {
            return 0.0;
        }
        return rewardSums.getOrDefault(problemId, 0.0) / n;
    }

    public double confidenceRadius(int problemId, int numArms) {
        int n = counts.getOrDefault(problemId, 0);
        if (n == 0) {
            return Double.POSITIVE_INFINITY;
        }
        double range = rewardMax - rewardMin;
        double denom = Math.max(1.0, delta);
        double logArg = (4.0 * Math.max(1, numArms) * n * n) / denom;
        return range * Math.sqrt(Math.log(Math.max(Math.E, logArg)) / (2.0 * n));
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

        List<Problem> active = new ArrayList<>();
        for (Problem p : ordered) {
            if (!eliminated.contains(p.id())) {
                active.add(p);
            }
        }
        if (active.isEmpty()) {
            active = ordered;
        }

        // Update elimination rule across active arms that have at least one pull.
        double maxLcb = Double.NEGATIVE_INFINITY;
        for (Problem p : active) {
            int n = counts.getOrDefault(p.id(), 0);
            if (n > 0) {
                double lcb = empiricalMean(p.id()) - confidenceRadius(p.id(), ordered.size());
                if (lcb > maxLcb) {
                    maxLcb = lcb;
                }
            }
        }
        if (Double.isFinite(maxLcb) && active.size() > 1) {
            List<Problem> surviving = new ArrayList<>();
            for (Problem p : active) {
                int n = counts.getOrDefault(p.id(), 0);
                if (n == 0) {
                    surviving.add(p);
                } else {
                    double ucb = empiricalMean(p.id()) + confidenceRadius(p.id(), ordered.size());
                    if (ucb >= maxLcb) {
                        surviving.add(p);
                    } else {
                        eliminated.add(p.id());
                    }
                }
            }
            if (!surviving.isEmpty()) {
                active = surviving;
            }
        }

        // Pick least-pulled active arm for balanced exploration.
        return active.stream()
                .min(Comparator.comparingInt((Problem p) -> counts.getOrDefault(p.id(), 0))
                        .thenComparingInt(Problem::id))
                .orElse(ordered.get(0));
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        MathGuards.requireFinite(reward, "reward");
        counts.merge(problemId, 1, Integer::sum);
        rewardSums.merge(problemId, MathGuards.clamp(reward, rewardMin, rewardMax), Double::sum);
        round++;
    }

    @Override
    public void reset() {
        counts.clear();
        rewardSums.clear();
        eliminated.clear();
        round = 0;
    }

    public int totalRounds() {
        return round;
    }
}
