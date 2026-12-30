package com.grindbandit.algorithms;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Contextual Bayes-UCB policy selecting the action whose upper posterior
 * quantile {@code Q(1 - 1 / (t * log^c(t)))} is highest (Kaufmann, Cappe,
 * Garivier 2012).
 */
public final class BayesUcbPolicy implements BanditPolicy {

    private final double c;
    private int step = 1;

    public BayesUcbPolicy() {
        this(0.0);
    }

    public BayesUcbPolicy(double c) {
        this.c = MathGuards.requireNonNegative(c, "c");
    }

    @Override
    public String name() {
        return "bayes_ucb";
    }

    public double quantileLevel() {
        double t = Math.max(2, step);
        double logFactor = Math.pow(Math.max(1.0, Math.log(t)), c);
        double alpha = MathGuards.clamp(1.0 / (t * logFactor), 1e-9, 0.49);
        return 1.0 - alpha;
    }

    public double score(double[] context, BanditState state) {
        double[] mean = state.posterior().mean();
        double[][] cov = state.posterior().covariance();
        double mu = VectorOps.dot(mean, context);
        double var = LinearSolver.stableQuadraticForm(cov, context);
        double sd = var > 0.0 ? Math.sqrt(var) : 0.0;
        double z = SpecialFunctions.normInv(quantileLevel());
        return mu + z * sd;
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
        Map<String, Double> snap = MasteryModel.masteryMap(state, nowSeconds);
        Problem best = ordered.get(0);
        double bestScore = score(ContextExtractor.extractV2(best, state, nowSeconds, snap), state);
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = score(ContextExtractor.extractV2(p, state, nowSeconds, snap), state);
            if (s > bestScore) {
                bestScore = s;
                best = p;
            }
        }
        step++;
        return best;
    }

    @Override
    public void reset() {
        step = 1;
    }

    public int steps() {
        return step - 1;
    }
}
