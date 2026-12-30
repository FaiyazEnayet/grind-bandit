package com.grindbandit.algorithms;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Combinatorial top-k slate recommender with greedy marginal topic diversity
 * penalty (MMR-style reranking over Linear Thompson Sampling scores).
 */
public final class CombinatorialBanditPolicy {

    private final double diversityLambda;

    public CombinatorialBanditPolicy(double diversityLambda) {
        this.diversityLambda = MathGuards.requireNonNegative(diversityLambda, "diversityLambda");
    }

    public CombinatorialBanditPolicy() {
        this(0.20);
    }

    public double diversityLambda() {
        return diversityLambda;
    }

    /**
     * Selects an ordered slate of up to {@code slateSize} distinct problems
     * balancing sampled reward score against topic overlap with already-picked
     * items in the slate.
     */
    public List<Problem> selectSlate(
            List<Problem> candidates,
            BanditState state,
            double nowSeconds,
            int slateSize,
            long seed) {
        MathGuards.requireNonNull(state, "state");
        MathGuards.requirePositiveInt(slateSize, "slateSize");
        if (candidates == null || candidates.isEmpty()) {
            return List.of();
        }

        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();
        int k = Math.min(slateSize, ordered.size());

        DeterministicRng rng = new DeterministicRng(seed);
        double[] theta = rng.nextMultivariateNormal(state.posterior().mean(), state.posterior().covariance());
        Map<String, Double> snapshot = MasteryModel.masteryMap(state, nowSeconds);
        double[] baseScores = new double[ordered.size()];
        for (int i = 0; i < ordered.size(); i++) {
            double[] ctx = ContextExtractor.extractV2(ordered.get(i), state, nowSeconds, snapshot);
            baseScores[i] = VectorOps.dot(theta, ctx);
        }

        List<Problem> slate = new ArrayList<>(k);
        boolean[] used = new boolean[ordered.size()];
        Set<String> coveredTopics = new HashSet<>();

        for (int slot = 0; slot < k; slot++) {
            int bestIdx = -1;
            double bestAdj = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < ordered.size(); i++) {
                if (used[i]) {
                    continue;
                }
                Problem p = ordered.get(i);
                int overlap = 0;
                for (String t : p.topics()) {
                    if (coveredTopics.contains(t)) {
                        overlap++;
                    }
                }
                double redundancy = p.topics().isEmpty() ? 0.0 : (double) overlap / p.topics().size();
                double adjusted = baseScores[i] - diversityLambda * redundancy;
                if (adjusted > bestAdj) {
                    bestAdj = adjusted;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) {
                break;
            }
            used[bestIdx] = true;
            Problem picked = ordered.get(bestIdx);
            slate.add(picked);
            coveredTopics.addAll(picked.topics());
        }
        return slate;
    }

    public static double slateTopicCoverage(List<Problem> slate) {
        if (slate == null || slate.isEmpty()) {
            return 0.0;
        }
        Set<String> uniqueTopics = new HashSet<>();
        int totalMentions = 0;
        for (Problem p : slate) {
            uniqueTopics.addAll(p.topics());
            totalMentions += p.topics().size();
        }
        return totalMentions == 0 ? 0.0 : (double) uniqueTopics.size() / totalMentions;
    }
}
