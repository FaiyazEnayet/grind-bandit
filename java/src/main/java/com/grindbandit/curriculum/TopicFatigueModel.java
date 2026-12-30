package com.grindbandit.curriculum;

import java.util.HashMap;
import java.util.Map;

/**
 * Exponential fatigue and recovery model preventing repetitive exposure to
 * the same skill topic within a single practice session.
 */
public final class TopicFatigueModel {

    private final double fatigueIncrement;
    private final double decayPerStep;
    private final double maxFatigue;
    private final Map<String, Double> fatigueByTopic = new HashMap<>();

    public TopicFatigueModel(double fatigueIncrement, double decayPerStep, double maxFatigue) {
        this.fatigueIncrement = Math.max(0.0, fatigueIncrement);
        this.decayPerStep = Math.max(0.0, Math.min(1.0, decayPerStep));
        this.maxFatigue = Math.max(0.1, maxFatigue);
    }

    public static TopicFatigueModel defaults() {
        return new TopicFatigueModel(0.35, 0.80, 1.0);
    }

    public void recordPractice(String topic) {
        for (Map.Entry<String, Double> e : fatigueByTopic.entrySet()) {
            e.setValue(e.getValue() * decayPerStep);
        }
        double cur = fatigueByTopic.getOrDefault(topic, 0.0);
        fatigueByTopic.put(topic, Math.min(maxFatigue, cur + fatigueIncrement));
    }

    public double fatigue(String topic) {
        return fatigueByTopic.getOrDefault(topic, 0.0);
    }

    public double scorePenalty(String topic) {
        return 1.0 - (fatigue(topic) / maxFatigue);
    }

    public void resetSession() {
        fatigueByTopic.clear();
    }
}
