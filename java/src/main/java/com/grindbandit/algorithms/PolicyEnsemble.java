package com.grindbandit.algorithms;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.ArrayList;
import java.util.List;

/**
 * Meta-policy ensemble combining multiple expert {@link BanditPolicy} instances
 * via multiplicative weights (EXP4-style) or fixed mixture probabilities.
 */
public final class PolicyEnsemble implements BanditPolicy {

    private final List<BanditPolicy> experts;
    private final double[] logWeights;
    private final double learningRate;
    private int lastExpertIndex = -1;
    private int lastSelectedProblemId = -1;

    public PolicyEnsemble(List<BanditPolicy> experts, double learningRate) {
        MathGuards.requireNonEmpty(experts, "experts");
        this.experts = List.copyOf(experts);
        this.learningRate = MathGuards.requireNonNegative(learningRate, "learningRate");
        this.logWeights = new double[experts.size()];
    }

    public PolicyEnsemble(List<BanditPolicy> experts) {
        this(experts, 0.25);
    }

    @Override
    public String name() {
        return "policy_ensemble";
    }

    public double[] expertProbabilities() {
        int m = experts.size();
        double maxLw = logWeights[0];
        for (int i = 1; i < m; i++) {
            maxLw = Math.max(maxLw, logWeights[i]);
        }
        double[] probs = new double[m];
        double sum = 0.0;
        for (int i = 0; i < m; i++) {
            probs[i] = Math.exp(logWeights[i] - maxLw);
            sum += probs[i];
        }
        for (int i = 0; i < m; i++) {
            probs[i] /= sum;
        }
        return probs;
    }

    public List<String> expertNames() {
        List<String> names = new ArrayList<>(experts.size());
        for (BanditPolicy p : experts) {
            names.add(p.name());
        }
        return names;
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
        double[] probs = expertProbabilities();
        int idx = new DeterministicRng(seed).sampleCategorical(probs);
        Problem chosen = experts.get(idx).select(candidates, state, nowSeconds, budgetMinutes, seed + 19L);
        lastExpertIndex = idx;
        lastSelectedProblemId = chosen == null ? -1 : chosen.id();
        return chosen;
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        MathGuards.requireFinite(reward, "reward");
        for (BanditPolicy expert : experts) {
            expert.observe(problemId, context, reward);
        }
        if (learningRate > 0.0 && lastExpertIndex >= 0 && lastSelectedProblemId == problemId) {
            double[] probs = expertProbabilities();
            double p = Math.max(probs[lastExpertIndex], 1e-6);
            double clipped = MathGuards.clamp(reward, -1.0, 1.0);
            double scaled = 0.5 * (clipped + 1.0);
            logWeights[lastExpertIndex] += (learningRate * scaled) / p;
        }
    }

    @Override
    public void reset() {
        for (int i = 0; i < logWeights.length; i++) {
            logWeights[i] = 0.0;
        }
        for (BanditPolicy expert : experts) {
            expert.reset();
        }
        lastExpertIndex = -1;
        lastSelectedProblemId = -1;
    }
}
