package com.grindbandit.algorithms;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Online Bayesian logistic regression contextual bandit using diagonal/full
 * Laplace approximation (Chapelle &amp; Li 2011). Supports both Thompson
 * sampling and UCB scoring modes for binary solve outcomes.
 */
public final class LogisticBanditPolicy implements BanditPolicy {

    public enum ScoringMode {
        THOMPSON,
        UCB
    }

    private final int dim;
    private final double priorPrecision;
    private final double stepSize;
    private final double ucbAlpha;
    private final ScoringMode mode;
    private double[] mapWeights;
    private double[][] hessian;

    public LogisticBanditPolicy(int dim, double priorPrecision, double stepSize,
            double ucbAlpha, ScoringMode mode) {
        this.dim = MathGuards.requirePositiveInt(dim, "dim");
        this.priorPrecision = MathGuards.requirePositive(priorPrecision, "priorPrecision");
        this.stepSize = MathGuards.requirePositive(stepSize, "stepSize");
        this.ucbAlpha = MathGuards.requireNonNegative(ucbAlpha, "ucbAlpha");
        this.mode = MathGuards.requireNonNull(mode, "mode");
        reset();
    }

    public static LogisticBanditPolicy thompson() {
        return new LogisticBanditPolicy(ContextExtractor.DIMENSION, 1.0, 0.25, 0.0, ScoringMode.THOMPSON);
    }

    public static LogisticBanditPolicy ucb(double alpha) {
        return new LogisticBanditPolicy(ContextExtractor.DIMENSION, 1.0, 0.25, alpha, ScoringMode.UCB);
    }

    @Override
    public String name() {
        return "logistic_" + mode.name().toLowerCase();
    }

    public double[] mapWeights() {
        return VectorOps.copy(mapWeights);
    }

    public double[][] posteriorCovariance() {
        return LinearSolver.inverseSpd(hessian);
    }

    public double predictProbability(double[] context) {
        MathGuards.requireMatchingDimension(context, dim, "context");
        return SpecialFunctions.sigmoid(VectorOps.dot(mapWeights, context));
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
        double[][] cov = posteriorCovariance();

        double[] sampledTheta = mode == ScoringMode.THOMPSON
                ? new DeterministicRng(seed).nextMultivariateNormal(mapWeights, cov)
                : null;

        Problem best = ordered.get(0);
        double bestScore = scoreCandidate(best, state, nowSeconds, snap, cov, sampledTheta);
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = scoreCandidate(p, state, nowSeconds, snap, cov, sampledTheta);
            if (s > bestScore) {
                bestScore = s;
                best = p;
            }
        }
        return best;
    }

    private double scoreCandidate(
            Problem p, BanditState state, double nowSeconds,
            Map<String, Double> snap, double[][] cov, double[] sampledTheta) {
        double[] x = ContextExtractor.extractV2(p, state, nowSeconds, snap);
        if (mode == ScoringMode.THOMPSON) {
            return SpecialFunctions.sigmoid(VectorOps.dot(sampledTheta, x));
        }
        double logitMean = VectorOps.dot(mapWeights, x);
        double var = LinearSolver.stableQuadraticForm(cov, x);
        double sd = var > 0.0 ? Math.sqrt(var) : 0.0;
        return SpecialFunctions.sigmoid(logitMean + ucbAlpha * sd);
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        if (context == null || context.length != dim) {
            return;
        }
        MathGuards.requireFiniteVector(context, "context");
        MathGuards.requireFinite(reward, "reward");
        double y = reward > 0.0 ? 1.0 : 0.0;

        // One Newton-style Laplace update step.
        double p = SpecialFunctions.sigmoid(VectorOps.dot(mapWeights, context));
        double w = Math.max(p * (1.0 - p), 1e-6);
        MatrixOps.addOuterInPlace(hessian, context, w);

        double[] grad = VectorOps.scale(context, p - y);
        double[] step = LinearSolver.solveSpd(hessian, grad);
        VectorOps.axpyInPlace(mapWeights, -stepSize, step);
    }

    @Override
    public void reset() {
        this.mapWeights = VectorOps.zeros(dim);
        this.hessian = MatrixOps.scaledIdentity(dim, priorPrecision);
    }
}
