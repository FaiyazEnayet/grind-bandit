package com.grindbandit.policies;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditPosterior;
import java.util.ArrayList;
import java.util.List;

/**
 * Analytic and Monte Carlo selection probability estimation matching
 * {@code bandit.analytic_pair_selection_probability} and
 * {@code bandit.estimate_selection_probabilities_with_error}.
 */
public final class SelectionProbabilities {

    public static final int DEFAULT_SAMPLES = 10_000;
    private static final int SCORE_CHUNK_ROWS = 2_000;

    public record Estimate(double[] probabilities, double[] standardErrors, int samples) {
    }

    private SelectionProbabilities() {
    }

    /**
     * Exact probability that candidate 1 beats candidate 2 under
     * {@code theta ~ N(mean, cov)}, matching
     * {@code bandit.analytic_pair_selection_probability} identically.
     */
    public static double analyticPairProbability(
            double[] mean, double[][] cov, double[] x1, double[] x2) {
        MathGuards.requireFiniteVector(mean, "mean");
        MathGuards.requireMatchingDimension(x1, mean.length, "x1");
        MathGuards.requireMatchingDimension(x2, mean.length, "x2");
        double[] d = VectorOps.sub(x1, x2);
        double meanDiff = VectorOps.dot(mean, d);
        double var = LinearSolver.stableQuadraticForm(cov, d);
        if (var <= 0.0) {
            if (meanDiff > 0.0) {
                return 1.0;
            }
            if (meanDiff < 0.0) {
                return 0.0;
            }
            return 0.5;
        }
        return 0.5 * (1.0 + SpecialFunctions.erf(meanDiff / Math.sqrt(2.0 * var)));
    }

    /**
     * Monte Carlo selection probabilities with add-one (Laplace) smoothing and
     * separate simulation standard error {@code sqrt(p * (1 - p) / samples)}.
     *
     * <p>Bitwise-identical context rows are collapsed before scoring so ties
     * deterministically resolve to the lowest-index candidate carrying that
     * context, matching the Python implementation's tie-break contract.
     */
    public static Estimate estimateWithError(
            BanditPosterior posterior,
            List<double[]> contexts,
            long seed,
            int samples) {
        MathGuards.requireNonNull(posterior, "posterior");
        MathGuards.requireNonEmpty(contexts, "contexts");
        MathGuards.requirePositiveInt(samples, "samples");

        int k = contexts.size();
        double[] mean = posterior.mean();
        double[][] cov = posterior.covariance();
        double[][] chol = LinearSolver.cholesky(cov);

        // Collapse bitwise-identical context rows preserving lowest-index representative.
        List<double[]> distinctList = new ArrayList<>();
        List<Integer> firstIdxList = new ArrayList<>();
        for (int i = 0; i < k; i++) {
            double[] ctx = contexts.get(i);
            MathGuards.requireMatchingDimension(ctx, mean.length, "contexts[" + i + "]");
            boolean found = false;
            for (double[] existing : distinctList) {
                if (VectorOps.bitwiseEquals(existing, ctx)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                distinctList.add(ctx);
                firstIdxList.add(i);
            }
        }
        int m = distinctList.size();
        double[][] distinct = distinctList.toArray(new double[0][]);
        int[] firstIdx = firstIdxList.stream().mapToInt(Integer::intValue).toArray();

        double[] counts = new double[k];
        DeterministicRng rng = new DeterministicRng(seed);
        for (int start = 0; start < samples; start += SCORE_CHUNK_ROWS) {
            int end = Math.min(start + SCORE_CHUNK_ROWS, samples);
            for (int r = start; r < end; r++) {
                double[] theta = rng.nextMultivariateNormalFromCholesky(mean, chol);
                int bestDistinct = 0;
                double bestScore = VectorOps.dot(theta, distinct[0]);
                for (int j = 1; j < m; j++) {
                    double s = VectorOps.dot(theta, distinct[j]);
                    if (s > bestScore || (s == bestScore && firstIdx[j] < firstIdx[bestDistinct])) {
                        bestScore = s;
                        bestDistinct = j;
                    }
                }
                counts[firstIdx[bestDistinct]] += 1.0;
            }
        }

        double[] probs = new double[k];
        double[] ses = new double[k];
        double denom = samples + (double) k;
        for (int i = 0; i < k; i++) {
            double raw = counts[i] / samples;
            probs[i] = (counts[i] + 1.0) / denom;
            ses[i] = Math.sqrt(raw * (1.0 - raw) / samples);
        }
        return new Estimate(probs, ses, samples);
    }

    public static double[] estimate(
            BanditPosterior posterior, List<double[]> contexts, long seed, int samples) {
        return estimateWithError(posterior, contexts, seed, samples).probabilities();
    }
}
