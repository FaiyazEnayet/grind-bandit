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
 * Adversarial multi-armed bandit family implementing EXP3, EXP3-IX (implicit
 * exploration for high-probability regret bounds), and EXP3.P (explicit
 * optimistic bias).
 *
 * <p>Rewards are expected to lie in {@code [rewardMin, rewardMax]} and are
 * internally rescaled to {@code [0, 1]} prior to importance-weighted loss
 * updates.
 */
public final class Exp3Policy implements BanditPolicy {

    public enum Variant {
        EXP3,
        EXP3_IX,
        EXP3_P
    }

    private final Variant variant;
    private final double gamma;
    private final double eta;
    private final double beta;
    private final double rewardMin;
    private final double rewardMax;
    private final Map<Integer, Double> logWeights = new LinkedHashMap<>();
    private final Map<Integer, Double> lastProbabilities = new LinkedHashMap<>();
    private int steps = 0;

    public Exp3Policy(Variant variant, double gamma, double eta, double beta,
            double rewardMin, double rewardMax) {
        this.variant = MathGuards.requireNonNull(variant, "variant");
        this.gamma = MathGuards.requireClosedInterval(gamma, 0.0, 1.0, "gamma");
        this.eta = MathGuards.requirePositive(eta, "eta");
        this.beta = MathGuards.requireNonNegative(beta, "beta");
        MathGuards.requireFinite(rewardMin, "rewardMin");
        MathGuards.requireFinite(rewardMax, "rewardMax");
        if (rewardMin >= rewardMax) {
            throw new IllegalArgumentException("rewardMin must be strictly less than rewardMax");
        }
        this.rewardMin = rewardMin;
        this.rewardMax = rewardMax;
    }

    public static Exp3Policy standard(double gamma) {
        return new Exp3Policy(Variant.EXP3, gamma, gamma, 0.0, -1.0, 1.0);
    }

    public static Exp3Policy implicitExploration(double eta, double ixGamma) {
        return new Exp3Policy(Variant.EXP3_IX, ixGamma, eta, 0.0, -1.0, 1.0);
    }

    public static Exp3Policy highProbability(double gamma, double eta, double beta) {
        return new Exp3Policy(Variant.EXP3_P, gamma, eta, beta, -1.0, 1.0);
    }

    @Override
    public String name() {
        return switch (variant) {
            case EXP3 -> "exp3";
            case EXP3_IX -> "exp3_ix";
            case EXP3_P -> "exp3_p";
        };
    }

    public Variant variant() {
        return variant;
    }

    public int steps() {
        return steps;
    }

    public double[] probabilities(List<Problem> candidates) {
        MathGuards.requireNonEmpty(candidates, "candidates");
        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();
        int k = ordered.size();
        double maxLogW = Double.NEGATIVE_INFINITY;
        double[] lw = new double[k];
        for (int i = 0; i < k; i++) {
            double v = logWeights.getOrDefault(ordered.get(i).id(), 0.0);
            lw[i] = v;
            if (v > maxLogW) {
                maxLogW = v;
            }
        }
        double[] expW = new double[k];
        double sumExp = 0.0;
        for (int i = 0; i < k; i++) {
            double e = Math.exp(lw[i] - maxLogW);
            expW[i] = e;
            sumExp += e;
        }
        double[] probs = new double[k];
        double mix = variant == Variant.EXP3_IX ? 0.0 : gamma;
        double uniformShare = mix / k;
        for (int i = 0; i < k; i++) {
            probs[i] = (1.0 - mix) * (expW[i] / sumExp) + uniformShare;
        }
        return probs;
    }

    public Map<Integer, Double> lastProbabilities() {
        return Map.copyOf(lastProbabilities);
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
        double[] probs = probabilities(ordered);
        lastProbabilities.clear();
        for (int i = 0; i < ordered.size(); i++) {
            lastProbabilities.put(ordered.get(i).id(), probs[i]);
        }
        int chosen = new DeterministicRng(seed).sampleCategorical(probs);
        return ordered.get(chosen);
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        MathGuards.requireFinite(reward, "reward");
        double scaled = MathGuards.clamp((reward - rewardMin) / (rewardMax - rewardMin), 0.0, 1.0);
        double loss = 1.0 - scaled;
        double p = lastProbabilities.getOrDefault(problemId, 1.0);
        if (p <= 0.0) {
            return;
        }

        if (variant == Variant.EXP3_IX) {
            double estLoss = loss / (p + gamma);
            double prev = logWeights.getOrDefault(problemId, 0.0);
            logWeights.put(problemId, prev - eta * estLoss);
        } else if (variant == Variant.EXP3_P) {
            int k = Math.max(1, lastProbabilities.size());
            double stepRate = eta / k;
            for (Map.Entry<Integer, Double> entry : lastProbabilities.entrySet()) {
                int armId = entry.getKey();
                double pa = entry.getValue();
                double gain = armId == problemId ? (scaled + beta) / pa : beta / pa;
                double prev = logWeights.getOrDefault(armId, 0.0);
                logWeights.put(armId, prev + stepRate * gain);
            }
        } else {
            int k = Math.max(1, lastProbabilities.size());
            double estGain = scaled / p;
            double prev = logWeights.getOrDefault(problemId, 0.0);
            logWeights.put(problemId, prev + (eta / k) * estGain);
        }
        steps++;
    }

    @Override
    public void reset() {
        logWeights.clear();
        lastProbabilities.clear();
        steps = 0;
    }

    public double entropyOfLastDistribution() {
        double h = 0.0;
        for (double p : lastProbabilities.values()) {
            if (p > 0.0) {
                h -= p * Math.log(p);
            }
        }
        return h;
    }

    public double maxWeightSpread() {
        if (logWeights.isEmpty()) {
            return 0.0;
        }
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (double v : logWeights.values()) {
            min = Math.min(min, v);
            max = Math.max(max, v);
        }
        return max - min;
    }
}
