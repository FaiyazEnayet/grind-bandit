package com.grindbandit.sim;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Latent learner skill profile driving synthetic contextual bandit rollouts.
 */
public final class LearnerProfile {

    private final String learnerId;
    private final Map<String, Double> trueSkills;
    private final double learningRate;
    private final double forgettingHalfLifeDays;
    private final double slipProbability;
    private final double guessProbability;

    public LearnerProfile(
            String learnerId,
            Map<String, Double> trueSkills,
            double learningRate,
            double forgettingHalfLifeDays,
            double slipProbability,
            double guessProbability) {
        this.learnerId = MathGuards.requireNonBlank(learnerId, "learnerId");
        MathGuards.requireNonNull(trueSkills, "trueSkills");
        this.trueSkills = new LinkedHashMap<>(trueSkills);
        this.learningRate = MathGuards.requirePositive(learningRate, "learningRate");
        this.forgettingHalfLifeDays = MathGuards.requirePositive(forgettingHalfLifeDays, "forgettingHalfLifeDays");
        this.slipProbability = MathGuards.requireProbability(slipProbability, "slipProbability");
        this.guessProbability = MathGuards.requireProbability(guessProbability, "guessProbability");
    }

    public String learnerId() {
        return learnerId;
    }

    public Map<String, Double> trueSkills() {
        return Collections.unmodifiableMap(trueSkills);
    }

    public double skill(String topic) {
        return trueSkills.getOrDefault(topic, 0.0);
    }

    public double learningRate() {
        return learningRate;
    }

    public double forgettingHalfLifeDays() {
        return forgettingHalfLifeDays;
    }

    public double slipProbability() {
        return slipProbability;
    }

    public double guessProbability() {
        return guessProbability;
    }

    public void boostSkill(String topic, double delta) {
        double current = trueSkills.getOrDefault(topic, 0.0);
        trueSkills.put(topic, MathGuards.clamp(current + delta, -4.0, 4.0));
    }

    public void decayTowardBaseline(double daysElapsed, double baseline) {
        if (daysElapsed <= 0.0) {
            return;
        }
        double w = Math.pow(0.5, daysElapsed / forgettingHalfLifeDays);
        for (Map.Entry<String, Double> e : trueSkills.entrySet()) {
            e.setValue(baseline + (e.getValue() - baseline) * w);
        }
    }

    public LearnerProfile copy() {
        return new LearnerProfile(
                learnerId, trueSkills, learningRate, forgettingHalfLifeDays,
                slipProbability, guessProbability);
    }

    public static LearnerProfile sample(String learnerId, List<String> topics, long seed) {
        DeterministicRng rng = new DeterministicRng(seed);
        Map<String, Double> skills = new LinkedHashMap<>();
        for (String t : topics) {
            skills.put(t, rng.nextNormal(0.0, 0.9));
        }
        return new LearnerProfile(
                learnerId,
                skills,
                rng.nextUniform(0.10, 0.30),
                rng.nextUniform(18.0, 45.0),
                rng.nextUniform(0.02, 0.08),
                rng.nextUniform(0.03, 0.12));
    }
}
