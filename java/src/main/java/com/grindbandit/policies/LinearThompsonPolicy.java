package com.grindbandit.policies;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.EligibilityPolicy;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditPosterior;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.model.RecommendationRecord;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Linear Thompson Sampling (LinTS) policy matching {@code grindbandit.bandit}.
 */
public final class LinearThompsonPolicy implements BanditPolicy {

    public static final double EXPLORATION_SCORE_SD = 0.5;
    public static final int DEFAULT_PROBABILITY_SAMPLES = SelectionProbabilities.DEFAULT_SAMPLES;

    private final int probabilitySamples;

    public LinearThompsonPolicy() {
        this(DEFAULT_PROBABILITY_SAMPLES);
    }

    public LinearThompsonPolicy(int probabilitySamples) {
        this.probabilitySamples = MathGuards.requirePositiveInt(probabilitySamples, "probabilitySamples");
    }

    @Override
    public String name() {
        return "lints";
    }

    public double[] sampleTheta(BanditPosterior posterior, long seed) {
        DeterministicRng rng = new DeterministicRng(seed);
        return rng.nextMultivariateNormal(posterior.mean(), posterior.covariance());
    }

    public RecommendationRecord buildRecommendation(
            BanditState state,
            List<Problem> candidates,
            double nowSeconds,
            long seed,
            String recommendationId) {
        return buildRecommendation(state, candidates, nowSeconds, seed, recommendationId, probabilitySamples);
    }

    public RecommendationRecord buildRecommendation(
            BanditState state,
            List<Problem> candidates,
            double nowSeconds,
            long seed,
            String recommendationId,
            int samples) {
        MathGuards.requireNonNull(state, "state");
        MathGuards.requireNonEmpty(candidates, "candidates");
        MathGuards.requireFinite(nowSeconds, "nowSeconds");
        MathGuards.requirePositiveInt(samples, "samples");

        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();

        Set<String> topicNames = new TreeSet<>();
        for (Problem p : ordered) {
            topicNames.addAll(p.topics());
        }
        Map<String, Double> masterySnapshot = new LinkedHashMap<>();
        for (String t : topicNames) {
            masterySnapshot.put(t, MasteryModel.mean(state, t, nowSeconds));
        }

        List<double[]> contexts = new ArrayList<>(ordered.size());
        for (Problem p : ordered) {
            contexts.add(ContextExtractor.extractV2(p, state, nowSeconds, masterySnapshot));
        }

        BanditPosterior posterior = state.posterior();
        double[] mean = posterior.mean();
        double[][] prec = posterior.precision();
        double[][] cov = posterior.covariance();

        long estimateSeed = seed + 1L;
        SelectionProbabilities.Estimate probEst = SelectionProbabilities.estimateWithError(
                posterior, contexts, estimateSeed, samples);

        DeterministicRng drawRng = new DeterministicRng(seed);
        double[] theta = drawRng.nextMultivariateNormal(mean, cov);

        int bestIdx = 0;
        double bestScore = VectorOps.dot(theta, contexts.get(0));
        double[] scores = new double[ordered.size()];
        scores[0] = bestScore;
        for (int i = 1; i < ordered.size(); i++) {
            double s = VectorOps.dot(theta, contexts.get(i));
            scores[i] = s;
            if (s > bestScore || (s == bestScore && ordered.get(i).id() < ordered.get(bestIdx).id())) {
                bestScore = s;
                bestIdx = i;
            }
        }

        double winnerVar = LinearSolver.stableQuadraticForm(cov, contexts.get(bestIdx));
        double winnerSd = winnerVar > 0.0 ? Math.sqrt(winnerVar) : 0.0;
        boolean isExploration = winnerSd >= EXPLORATION_SCORE_SD;

        List<RecommendationRecord.CandidateEntry> entries = new ArrayList<>(ordered.size());
        boolean reviewMode = false;
        for (int i = 0; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            EligibilityPolicy.Assessment a = EligibilityPolicy.assess(p, state, nowSeconds);
            if (i == bestIdx && a.eligibilityClass() == EligibilityPolicy.EligibilityClass.DUE_REVIEW) {
                reviewMode = true;
            }
            entries.add(new RecommendationRecord.CandidateEntry(
                    p.id(),
                    contexts.get(i),
                    probEst.probabilities()[i],
                    probEst.standardErrors()[i],
                    scores[i],
                    a.eligibilityClass().code(),
                    a.reason()));
        }

        return new RecommendationRecord(
                recommendationId == null ? "rec-" + seed : recommendationId,
                nowSeconds,
                ContextExtractor.FEATURE_VERSION_V2,
                ContextExtractor.FEATURE_NAMES,
                seed,
                estimateSeed,
                samples,
                ordered.get(bestIdx).id(),
                theta,
                mean,
                prec,
                entries,
                reviewMode,
                isExploration,
                winnerSd);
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
        double[] theta = sampleTheta(state.posterior(), seed);
        Map<String, Double> snapshot = MasteryModel.masteryMap(state, nowSeconds);
        Problem best = ordered.get(0);
        double bestScore = VectorOps.dot(theta, ContextExtractor.extractV2(best, state, nowSeconds, snapshot));
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = VectorOps.dot(theta, ContextExtractor.extractV2(p, state, nowSeconds, snapshot));
            if (s > bestScore) {
                bestScore = s;
                best = p;
            }
        }
        return best;
    }
}
