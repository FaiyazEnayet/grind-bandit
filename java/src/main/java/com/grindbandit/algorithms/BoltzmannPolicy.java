package com.grindbandit.algorithms;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Boltzmann (Gibbs) exploration policy over linear expected rewards with
 * configurable temperature annealing schedules (constant, linear, exponential,
 * logarithmic, and inverse-sqrt).
 */
public final class BoltzmannPolicy implements BanditPolicy {

    public enum Schedule {
        CONSTANT,
        EXPONENTIAL,
        INVERSE_SQRT,
        LOGARITHMIC
    }

    private final double initialTemperature;
    private final double minTemperature;
    private final double decayRate;
    private final Schedule schedule;
    private int steps = 0;

    public BoltzmannPolicy(double initialTemperature, double minTemperature,
            double decayRate, Schedule schedule) {
        this.initialTemperature = MathGuards.requirePositive(initialTemperature, "initialTemperature");
        this.minTemperature = MathGuards.requirePositive(minTemperature, "minTemperature");
        if (minTemperature > initialTemperature) {
            throw new IllegalArgumentException("minTemperature must be <= initialTemperature");
        }
        this.decayRate = MathGuards.requireNonNegative(decayRate, "decayRate");
        this.schedule = MathGuards.requireNonNull(schedule, "schedule");
    }

    public static BoltzmannPolicy constant(double temperature) {
        return new BoltzmannPolicy(temperature, temperature, 0.0, Schedule.CONSTANT);
    }

    public static BoltzmannPolicy annealed(double initialTemp, double minTemp, double decayRate) {
        return new BoltzmannPolicy(initialTemp, minTemp, decayRate, Schedule.EXPONENTIAL);
    }

    @Override
    public String name() {
        return "boltzmann_" + schedule.name().toLowerCase();
    }

    public double currentTemperature() {
        double raw = switch (schedule) {
            case CONSTANT -> initialTemperature;
            case EXPONENTIAL -> initialTemperature * Math.exp(-decayRate * steps);
            case INVERSE_SQRT -> initialTemperature / Math.sqrt(1.0 + decayRate * steps);
            case LOGARITHMIC -> initialTemperature / (1.0 + decayRate * Math.log1p(steps));
        };
        return Math.max(minTemperature, raw);
    }

    public double[] selectionProbabilities(
            List<Problem> candidates, BanditState state, double nowSeconds) {
        MathGuards.requireNonEmpty(candidates, "candidates");
        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();
        Map<String, Double> snapshot = MasteryModel.masteryMap(state, nowSeconds);
        double[] scores = new double[ordered.size()];
        for (int i = 0; i < ordered.size(); i++) {
            double[] ctx = ContextExtractor.extractV2(ordered.get(i), state, nowSeconds, snapshot);
            scores[i] = state.posterior().expectedReward(ctx);
        }
        return SpecialFunctions.softmax(scores, currentTemperature());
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
        double[] probs = selectionProbabilities(ordered, state, nowSeconds);
        int chosen = new DeterministicRng(seed).sampleCategorical(probs);
        steps++;
        return ordered.get(chosen);
    }

    @Override
    public void reset() {
        steps = 0;
    }

    public int steps() {
        return steps;
    }
}
