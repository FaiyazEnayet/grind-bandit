package com.grindbandit.mastery;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Difficulty;
import com.grindbandit.model.Problem;
import com.grindbandit.model.TopicState;
import java.util.List;
import java.util.Map;

/**
 * Extracts normalized {@code context-v2} and {@code context-v1} feature vectors
 * matching {@code bandit.context} and {@code bandit.context_v1} exactly.
 */
public final class ContextExtractor {

    public static final String FEATURE_VERSION_V2 = "context-v2";
    public static final String FEATURE_VERSION_V1 = "context-v1";
    public static final double RECENCY_CAP_DAYS = 30.0;
    public static final List<String> FEATURE_NAMES = List.of(
            "gap_min", "gap_mean", "difficulty_match", "recency", "bias");
    public static final int DIMENSION = 5;

    private ContextExtractor() {
    }

    public static String weakestTopic(Problem problem, Map<String, Double> topicMastery) {
        MathGuards.requireNonNull(problem, "problem");
        String best = null;
        double bestVal = Double.POSITIVE_INFINITY;
        for (String topic : problem.topics()) {
            double m = topicMastery != null && topicMastery.containsKey(topic)
                    ? topicMastery.get(topic)
                    : 0.5;
            if (m < bestVal) {
                bestVal = m;
                best = topic;
            }
        }
        return best;
    }

    public static double[] extractV2(
            Problem problem, BanditState state, double nowSeconds, Map<String, Double> masterySnapshot) {
        return extract(problem, state, nowSeconds, FEATURE_VERSION_V2, masterySnapshot);
    }

    public static double[] extractV2(Problem problem, BanditState state, double nowSeconds) {
        return extract(problem, state, nowSeconds, FEATURE_VERSION_V2, null);
    }

    public static double[] extractV1(
            Problem problem, BanditState state, double nowSeconds, Map<String, Double> masterySnapshot) {
        return extract(problem, state, nowSeconds, FEATURE_VERSION_V1, masterySnapshot);
    }

    public static double[] extract(
            Problem problem,
            BanditState state,
            double nowSeconds,
            String version,
            Map<String, Double> masterySnapshot) {
        MathGuards.requireNonNull(problem, "problem");
        MathGuards.requireNonNull(state, "state");
        MathGuards.requireFinite(nowSeconds, "nowSeconds");

        double minM = Double.POSITIVE_INFINITY;
        double sumM = 0.0;
        for (String topic : problem.topics()) {
            double m = (masterySnapshot != null && masterySnapshot.containsKey(topic))
                    ? masterySnapshot.get(topic)
                    : MasteryModel.mean(state, topic, nowSeconds);
            if (m < minM) {
                minM = m;
            }
            sumM += m;
        }
        double gapMin = 1.0 - minM;
        double gapMean = 1.0 - sumM / problem.topics().size();
        double diffMatch = 1.0 - Math.abs(problem.difficulty().numericValue() - Difficulty.targetDifficulty(minM));

        double recency;
        if (FEATURE_VERSION_V1.equals(version)) {
            Double minDays = null;
            for (String topic : problem.topics()) {
                TopicState ts = state.getTopicIfPresent(topic);
                Double last = ts == null ? null : ts.lastTs();
                if (last != null) {
                    double d = (nowSeconds - last) / MasteryModel.SECONDS_PER_DAY;
                    if (minDays == null || d < minDays) {
                        minDays = d;
                    }
                }
            }
            recency = minDays == null
                    ? 1.0
                    : MathGuards.clamp(minDays, 0.0, RECENCY_CAP_DAYS) / RECENCY_CAP_DAYS;
        } else {
            double maxDays = Double.NEGATIVE_INFINITY;
            for (String topic : problem.topics()) {
                TopicState ts = state.getTopicIfPresent(topic);
                Double last = ts == null ? null : ts.lastTs();
                double d = last == null
                        ? RECENCY_CAP_DAYS
                        : (nowSeconds - last) / MasteryModel.SECONDS_PER_DAY;
                if (d > maxDays) {
                    maxDays = d;
                }
            }
            recency = MathGuards.clamp(maxDays, 0.0, RECENCY_CAP_DAYS) / RECENCY_CAP_DAYS;
        }
        return new double[] {gapMin, gapMean, diffMatch, recency, 1.0};
    }
}
