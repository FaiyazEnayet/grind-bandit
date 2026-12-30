package com.grindbandit.algorithms;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Non-stationary Discounted Linear Thompson Sampling maintaining an
 * exponentially forgotten Gram matrix {@code V_t = gamma * V_{t-1} + x x^T + (1-gamma)*lambda*I}
 * to adapt quickly under learner skill drift.
 */
public final class DiscountedLinTsPolicy implements BanditPolicy {

    private final int dim;
    private final double discountGamma;
    private final double lambda;
    private final double sigma2;
    private double[][] gram;
    private double[] response;

    public DiscountedLinTsPolicy(int dim, double discountGamma, double lambda, double sigma2) {
        this.dim = MathGuards.requirePositiveInt(dim, "dim");
        this.discountGamma = MathGuards.requireOpenInterval(discountGamma, 0.0, 1.0, "discountGamma");
        this.lambda = MathGuards.requirePositive(lambda, "lambda");
        this.sigma2 = MathGuards.requirePositive(sigma2, "sigma2");
        reset();
    }

    public static DiscountedLinTsPolicy defaultConfig() {
        return new DiscountedLinTsPolicy(ContextExtractor.DIMENSION, 0.96, 1.0, 0.1);
    }

    @Override
    public String name() {
        return "discounted_lints";
    }

    public double[] posteriorMean() {
        return LinearSolver.solveSpd(gram, response);
    }

    public double[][] posteriorCovariance() {
        return MatrixOps.scale(LinearSolver.inverseSpd(gram), sigma2);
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
        double[] theta = new DeterministicRng(seed)
                .nextMultivariateNormal(posteriorMean(), posteriorCovariance());
        Map<String, Double> snap = MasteryModel.masteryMap(state, nowSeconds);
        Problem best = ordered.get(0);
        double bestScore = VectorOps.dot(theta, ContextExtractor.extractV2(best, state, nowSeconds, snap));
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = VectorOps.dot(theta, ContextExtractor.extractV2(p, state, nowSeconds, snap));
            if (s > bestScore) {
                bestScore = s;
                best = p;
            }
        }
        return best;
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        if (context == null || context.length != dim) {
            return;
        }
        MathGuards.requireFiniteVector(context, "context");
        MathGuards.requireFinite(reward, "reward");
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                gram[i][j] *= discountGamma;
            }
            gram[i][i] += (1.0 - discountGamma) * lambda;
            response[i] *= discountGamma;
        }
        MatrixOps.addOuterInPlace(gram, context, 1.0);
        VectorOps.axpyInPlace(response, reward, context);
    }

    @Override
    public void reset() {
        this.gram = MatrixOps.scaledIdentity(dim, lambda);
        this.response = VectorOps.zeros(dim);
    }
}
