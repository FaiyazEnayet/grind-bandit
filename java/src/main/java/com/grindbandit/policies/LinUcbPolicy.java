package com.grindbandit.policies;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Shared-parameter LinUCB contextual bandit policy maintaining ridge matrix
 * {@code A = lambda I + sum x x^T} and response vector {@code b = sum r x}.
 *
 * <p>Selects {@code argmax_a (theta_hat^T x_a + alpha * sqrt(x_a^T A^-1 x_a))}
 * with deterministic lowest-problem-ID tie breaking.
 */
public final class LinUcbPolicy implements BanditPolicy {

    private final int dim;
    private final double alpha;
    private final double lambda;
    private double[][] designMatrix;
    private double[] responseVector;
    private double[][] cachedInverse;
    private double[] cachedTheta;

    public LinUcbPolicy(double alpha) {
        this(ContextExtractor.DIMENSION, alpha, 1.0);
    }

    public LinUcbPolicy(int dim, double alpha, double lambda) {
        this.dim = MathGuards.requirePositiveInt(dim, "dim");
        this.alpha = MathGuards.requireNonNegative(alpha, "alpha");
        this.lambda = MathGuards.requirePositive(lambda, "lambda");
        reset();
    }

    @Override
    public String name() {
        return "linucb";
    }

    public double alpha() {
        return alpha;
    }

    public double lambda() {
        return lambda;
    }

    private void ensureSolved() {
        if (cachedInverse == null || cachedTheta == null) {
            cachedInverse = LinearSolver.inverseSpd(designMatrix);
            cachedTheta = MatrixOps.matVec(cachedInverse, responseVector);
        }
    }

    public double[] theta() {
        ensureSolved();
        return VectorOps.copy(cachedTheta);
    }

    public double score(double[] context) {
        MathGuards.requireMatchingDimension(context, dim, "context");
        ensureSolved();
        double mean = VectorOps.dot(cachedTheta, context);
        double var = LinearSolver.stableQuadraticForm(cachedInverse, context);
        double bonus = alpha * (var > 0.0 ? Math.sqrt(var) : 0.0);
        return mean + bonus;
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
        Map<String, Double> snapshot = MasteryModel.masteryMap(state, nowSeconds);
        Problem best = ordered.get(0);
        double bestScore = score(ContextExtractor.extractV2(best, state, nowSeconds, snapshot));
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = score(ContextExtractor.extractV2(p, state, nowSeconds, snapshot));
            if (s > bestScore) {
                bestScore = s;
                best = p;
            }
        }
        return best;
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        MathGuards.requireMatchingDimension(context, dim, "context");
        MathGuards.requireFiniteVector(context, "context");
        MathGuards.requireFinite(reward, "reward");
        MatrixOps.addOuterInPlace(designMatrix, context, 1.0);
        VectorOps.axpyInPlace(responseVector, reward, context);
        cachedInverse = null;
        cachedTheta = null;
    }

    @Override
    public void reset() {
        this.designMatrix = MatrixOps.scaledIdentity(dim, lambda);
        this.responseVector = VectorOps.zeros(dim);
        this.cachedInverse = null;
        this.cachedTheta = null;
    }
}
