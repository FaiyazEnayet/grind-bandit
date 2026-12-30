package com.grindbandit.algorithms;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Conjugate Beta-Bernoulli multi-armed Thompson sampling with an exact
 * Marsaglia-Tsang Gamma sampler.
 */
public final class ThompsonBetaBernoulliPolicy implements BanditPolicy {

    private final double priorAlpha;
    private final double priorBeta;
    private final double rewardMin;
    private final double rewardMax;
    private final Map<Integer, double[]> params = new LinkedHashMap<>();

    public ThompsonBetaBernoulliPolicy() {
        this(1.0, 1.0, -1.0, 1.0);
    }

    public ThompsonBetaBernoulliPolicy(double priorAlpha, double priorBeta,
            double rewardMin, double rewardMax) {
        this.priorAlpha = MathGuards.requirePositive(priorAlpha, "priorAlpha");
        this.priorBeta = MathGuards.requirePositive(priorBeta, "priorBeta");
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
        return "thompson_beta_bernoulli";
    }

    public double[] posteriorParams(int problemId) {
        double[] ab = params.get(problemId);
        if (ab == null) {
            return new double[] {priorAlpha, priorBeta};
        }
        return new double[] {ab[0], ab[1]};
    }

    public double posteriorMean(int problemId) {
        double[] ab = posteriorParams(problemId);
        return ab[0] / (ab[0] + ab[1]);
    }

    public double posteriorVariance(int problemId) {
        double[] ab = posteriorParams(problemId);
        double s = ab[0] + ab[1];
        return (ab[0] * ab[1]) / (s * s * (s + 1.0));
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
        DeterministicRng rng = new DeterministicRng(seed);
        Problem best = ordered.get(0);
        double bestSample = sampleBeta(rng, posteriorParams(best.id()));
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = sampleBeta(rng, posteriorParams(p.id()));
            if (s > bestSample) {
                bestSample = s;
                best = p;
            }
        }
        return best;
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        MathGuards.requireFinite(reward, "reward");
        double scaled = MathGuards.clamp((reward - rewardMin) / (rewardMax - rewardMin), 0.0, 1.0);
        double[] ab = params.computeIfAbsent(problemId, k -> new double[] {priorAlpha, priorBeta});
        ab[0] += scaled;
        ab[1] += (1.0 - scaled);
    }

    @Override
    public void reset() {
        params.clear();
    }

    /**
     * Samples Beta(a, b) via two independent Gamma draws.
     */
    public static double sampleBeta(DeterministicRng rng, double alpha, double beta) {
        double ga = sampleGamma(rng, alpha);
        double gb = sampleGamma(rng, beta);
        double total = ga + gb;
        if (total <= 0.0) {
            return alpha / (alpha + beta);
        }
        return ga / total;
    }

    private static double sampleBeta(DeterministicRng rng, double[] ab) {
        return sampleBeta(rng, ab[0], ab[1]);
    }

    /**
     * Marsaglia-Tsang (2000) sampler for Gamma(shape, scale=1).
     */
    public static double sampleGamma(DeterministicRng rng, double shape) {
        MathGuards.requirePositive(shape, "shape");
        if (shape < 1.0) {
            double u = rng.nextOpenDouble();
            return sampleGamma(rng, shape + 1.0) * Math.pow(u, 1.0 / shape);
        }
        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.sqrt(9.0 * d);
        while (true) {
            double x = rng.nextGaussian();
            double v = 1.0 + c * x;
            if (v <= 0.0) {
                continue;
            }
            v = v * v * v;
            double u = rng.nextOpenDouble();
            double x2 = x * x;
            if (u < 1.0 - 0.0331 * x2 * x2) {
                return d * v;
            }
            if (Math.log(u) < 0.5 * x2 + d * (1.0 - v + Math.log(v))) {
                return d * v;
            }
        }
    }
}
