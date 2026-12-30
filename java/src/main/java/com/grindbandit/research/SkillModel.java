package com.grindbandit.research;

import com.grindbandit.calibration.CalibrationDiagnostics;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Online Rasch / 1PL IRT and Elo skill-rating model matching
 * {@code grindbandit.research.skill_model}.
 */
public final class SkillModel {

    public record Interaction(
            String learnerId,
            String problemId,
            String topic,
            double itemDifficulty,
            boolean solved) {

        public Interaction {
            MathGuards.requireNonBlank(learnerId, "learnerId");
            MathGuards.requireNonBlank(problemId, "problemId");
            MathGuards.requireNonBlank(topic, "topic");
            MathGuards.requireFinite(itemDifficulty, "itemDifficulty");
        }
    }

    public record EvaluationMetrics(
            double logLoss,
            double brierScore,
            double accuracy,
            int nInteractions,
            int nLearners,
            int nTopics) {
    }

    private final double learningRate;
    private final double topicWeight;
    private final double l2Decay;
    private final Map<String, Double> learnerRatings = new LinkedHashMap<>();
    private final Map<String, Double> topicRatings = new LinkedHashMap<>();
    private final Map<String, Double> itemDifficulties = new LinkedHashMap<>();

    public SkillModel() {
        this(0.25, 0.5, 0.002);
    }

    public SkillModel(double learningRate, double topicWeight, double l2Decay) {
        this.learningRate = MathGuards.requirePositive(learningRate, "learningRate");
        this.topicWeight = MathGuards.requireNonNegative(topicWeight, "topicWeight");
        this.l2Decay = MathGuards.requireNonNegative(l2Decay, "l2Decay");
    }

    public double learnerSkill(String learnerId) {
        return learnerRatings.getOrDefault(learnerId, 0.0);
    }

    public double topicSkill(String learnerId, String topic) {
        return topicRatings.getOrDefault(key(learnerId, topic), 0.0);
    }

    public double itemDifficulty(String problemId, double fallback) {
        return itemDifficulties.getOrDefault(problemId, fallback);
    }

    public double predictSolveProbability(String learnerId, String problemId, String topic, double priorDifficulty) {
        double theta = learnerSkill(learnerId) + topicWeight * topicSkill(learnerId, topic);
        double beta = itemDifficulty(problemId, priorDifficulty);
        return SpecialFunctions.sigmoid(theta - beta);
    }

    /**
     * Prequential (predict-then-update) update returning the predicted solve
     * probability prior to seeing the outcome.
     */
    public double observe(Interaction interaction) {
        double p = predictSolveProbability(
                interaction.learnerId(),
                interaction.problemId(),
                interaction.topic(),
                interaction.itemDifficulty());
        double y = interaction.solved() ? 1.0 : 0.0;
        double err = y - p;

        double theta = learnerSkill(interaction.learnerId());
        String tk = key(interaction.learnerId(), interaction.topic());
        double tSkill = topicRatings.getOrDefault(tk, 0.0);
        double beta = itemDifficulty(interaction.problemId(), interaction.itemDifficulty());

        double newTheta = theta * (1.0 - l2Decay) + learningRate * err;
        double newTopic = tSkill * (1.0 - l2Decay) + learningRate * topicWeight * err;
        double newBeta = beta * (1.0 - l2Decay) - 0.5 * learningRate * err;

        learnerRatings.put(interaction.learnerId(), MathGuards.clamp(newTheta, -6.0, 6.0));
        topicRatings.put(tk, MathGuards.clamp(newTopic, -6.0, 6.0));
        itemDifficulties.put(interaction.problemId(), MathGuards.clamp(newBeta, -6.0, 6.0));
        return p;
    }

    public EvaluationMetrics fitPrequential(List<Interaction> stream) {
        MathGuards.requireNonEmpty(stream, "stream");
        int n = stream.size();
        double[] preds = new double[n];
        double[] outcomes = new double[n];
        int correct = 0;

        for (int i = 0; i < n; i++) {
            Interaction inter = stream.get(i);
            double p = observe(inter);
            preds[i] = p;
            outcomes[i] = inter.solved() ? 1.0 : 0.0;
            boolean predSolved = p >= 0.5;
            if (predSolved == inter.solved()) {
                correct++;
            }
        }
        return new EvaluationMetrics(
                CalibrationDiagnostics.computeLogLoss(preds, outcomes),
                CalibrationDiagnostics.computeBrierScore(preds, outcomes),
                (double) correct / n,
                n,
                learnerRatings.size(),
                topicRatings.size());
    }

    public Map<String, Double> learnerRatings() {
        return Collections.unmodifiableMap(learnerRatings);
    }

    public Map<String, Double> itemDifficulties() {
        return Collections.unmodifiableMap(itemDifficulties);
    }

    private static String key(String learnerId, String topic) {
        return learnerId + "::" + topic;
    }
}
