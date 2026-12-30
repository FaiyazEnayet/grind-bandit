package com.grindbandit.algorithms;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * KL-UCB policy for bounded rewards in {@code [rewardMin, rewardMax]} using
 * binary search over the Bernoulli Kullback-Leibler divergence ball
 * (Garivier &amp; Cappe 2011).
 */
public final class KlUcbPolicy implements BanditPolicy {

    private final double c;
    private final double rewardMin;
    private final double rewardMax;
    private final Map<Integer, Integer> counts = new HashMap<>();
    private final Map<Integer, Double> sumScaled = new HashMap<>();
    private int totalPulls = 0;

    public KlUcbPolicy() {
        this(3.0, -1.0, 1.0);
    }

    public KlUcbPolicy(double c, double rewardMin, double rewardMax) {
        this.c = MathGuards.requireNonNegative(c, "c");
        MathGuards.requireFinite(rewardMin, "rewardMin");
        MathGuards.requireFinite(rewardMax, "rewardMax");
        if (rewardMin >= rewardMax) {
            throw new IllegalArgumentException("rewardMin must be < rewardMax");
        }
        this.rewardMin = rewardMin;
        this.rewardMax = rewardMax;
    }

    @Override
    public String name() {
        return "kl_ucb";
    }

    public static double klBernoulli(double p, double q) {
        double eps = 1e-12;
        double pc = MathGuards.clamp(p, eps, 1.0 - eps);
        double qc = MathGuards.clamp(q, eps, 1.0 - eps);
        return pc * Math.log(pc / qc) + (1.0 - pc) * Math.log((1.0 - pc) / (1.0 - qc));
    }

    public double upperConfidenceBound(int problemId) {
        int n = counts.getOrDefault(problemId, 0);
        if (n == 0) {
            return Double.POSITIVE_INFINITY;
        }
        double pHat = MathGuards.clamp(sumScaled.getOrDefault(problemId, 0.0) / n, 0.0, 1.0);
        if (pHat >= 1.0 - 1e-12) {
            return 1.0;
        }
        double t = Math.max(2, totalPulls);
        double rhs = (Math.log(t) + c * Math.log(Math.log(t))) / n;
        double lo = pHat;
        double hi = 1.0;
        for (int iter = 0; iter < 32; iter++) {
            double mid = 0.5 * (lo + hi);
            if (klBernoulli(pHat, mid) <= rhs) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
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
        double bestUcb = upperConfidenceBound(best.id());
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double u = upperConfidenceBound(p.id());
            if (u > bestUcb) {
                bestUcb = u;
                best = p;
            }
        }
        return best;
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        MathGuards.requireFinite(reward, "reward");
        double scaled = MathGuards.clamp((reward - rewardMin) / (rewardMax - rewardMin), 0.0, 1.0);
        counts.merge(problemId, 1, Integer::sum);
        sumScaled.merge(problemId, scaled, Double::sum);
        totalPulls++;
    }

    @Override
    public void reset() {
        counts.clear();
        sumScaled.clear();
        totalPulls = 0;
    }

    /**
     * Convenience helper computing a ridge-weighted linear upper bound for
     * contextual comparison tests.
     */
    public static double contextualRidgeScore(
            double[][] design, double[] response, Problem problem,
            BanditState state, double nowSeconds, double alpha) {
        Map<String, Double> snap = MasteryModel.masteryMap(state, nowSeconds);
        double[] x = ContextExtractor.extractV2(problem, state, nowSeconds, snap);
        double[][] inv = LinearSolver.inverseSpd(design);
        double[] theta = MatrixOps.matVec(inv, response);
        double var = LinearSolver.stableQuadraticForm(inv, x);
        return VectorOps.dot(theta, x) + alpha * (var > 0.0 ? Math.sqrt(var) : 0.0);
    }
}
