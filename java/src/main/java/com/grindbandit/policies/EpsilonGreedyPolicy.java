package com.grindbandit.policies;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Epsilon-greedy contextual bandit policy using the shared linear posterior mean
 * for exploitation and uniform random selection for exploration, with optional
 * inverse-sqrt schedule decay.
 */
public final class EpsilonGreedyPolicy implements BanditPolicy {

    private final double initialEpsilon;
    private final double minEpsilon;
    private final double decayPerStep;
    private int steps;

    public EpsilonGreedyPolicy(double epsilon) {
        this(epsilon, epsilon, 0.0);
    }

    public EpsilonGreedyPolicy(double initialEpsilon, double minEpsilon, double decayPerStep) {
        this.initialEpsilon = MathGuards.requireProbability(initialEpsilon, "initialEpsilon");
        this.minEpsilon = MathGuards.requireProbability(minEpsilon, "minEpsilon");
        if (minEpsilon > initialEpsilon) {
            throw new IllegalArgumentException("minEpsilon must be <= initialEpsilon");
        }
        this.decayPerStep = MathGuards.requireNonNegative(decayPerStep, "decayPerStep");
        this.steps = 0;
    }

    @Override
    public String name() {
        return "epsilon_greedy";
    }

    public double currentEpsilon() {
        if (decayPerStep == 0.0) {
            return initialEpsilon;
        }
        double decayed = initialEpsilon / (1.0 + decayPerStep * steps);
        return Math.max(minEpsilon, decayed);
    }

    /**
     * Exact action selection probabilities under epsilon-greedy over {@code candidates}
     * (useful for logged propensity verification and OPE).
     */
    public double[] selectionProbabilities(
            List<Problem> candidates, BanditState state, double nowSeconds) {
        MathGuards.requireNonEmpty(candidates, "candidates");
        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();
        int k = ordered.size();
        double eps = currentEpsilon();
        int bestIdx = argmaxExpectedReward(ordered, state, nowSeconds);
        double[] probs = new double[k];
        double exploreShare = eps / k;
        for (int i = 0; i < k; i++) {
            probs[i] = exploreShare + (i == bestIdx ? (1.0 - eps) : 0.0);
        }
        return probs;
    }

    private int argmaxExpectedReward(
            List<Problem> ordered, BanditState state, double nowSeconds) {
        Map<String, Double> snapshot = MasteryModel.masteryMap(state, nowSeconds);
        int bestIdx = 0;
        double bestVal = state.posterior().expectedReward(
                ContextExtractor.extractV2(ordered.get(0), state, nowSeconds, snapshot));
        for (int i = 1; i < ordered.size(); i++) {
            double val = state.posterior().expectedReward(
                    ContextExtractor.extractV2(ordered.get(i), state, nowSeconds, snapshot));
            if (val > bestVal) {
                bestVal = val;
                bestIdx = i;
            }
        }
        return bestIdx;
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
        double eps = currentEpsilon();
        steps++;
        if (rng.nextBernoulli(eps)) {
            return ordered.get(rng.nextInt(ordered.size()));
        }
        return ordered.get(argmaxExpectedReward(ordered, state, nowSeconds));
    }

    @Override
    public void reset() {
        this.steps = 0;
    }
}
