package com.grindbandit.mastery;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.AttemptRecord;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.TopicState;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Per-topic Beta-Bernoulli skill model with exponential forgetting toward
 * the uniform {@code Beta(1, 1)} prior, matching {@code mastery.py}.
 */
public final class MasteryModel {

    public static final double HALF_LIFE_DAYS = 30.0;
    public static final double SECONDS_PER_DAY = 86_400.0;

    public record DecayedCounts(double alpha, double beta) {
        public double mean() {
            return alpha / (alpha + beta);
        }
    }

    private MasteryModel() {
    }

    public static DecayedCounts decayedCounts(BanditState state, String topic, Double nowSeconds) {
        MathGuards.requireNonNull(state, "state");
        MathGuards.requireNonBlank(topic, "topic");
        TopicState ts = state.getTopicIfPresent(topic);
        if (ts == null) {
            return new DecayedCounts(1.0, 1.0);
        }
        Double last = ts.lastTs();
        if (nowSeconds == null || last == null || nowSeconds <= last) {
            return new DecayedCounts(ts.alpha(), ts.beta());
        }
        MathGuards.requireFinite(nowSeconds, "nowSeconds");
        double halfLife = MathGuards.requirePositive(state.halfLifeDays(), "halfLifeDays");
        double daysElapsed = (nowSeconds - last) / SECONDS_PER_DAY;
        double w = Math.pow(0.5, daysElapsed / halfLife);
        return new DecayedCounts(
                1.0 + (ts.alpha() - 1.0) * w,
                1.0 + (ts.beta() - 1.0) * w);
    }

    public static double mean(BanditState state, String topic, Double nowSeconds) {
        return decayedCounts(state, topic, nowSeconds).mean();
    }

    public static Map<String, Double> masteryMap(BanditState state, Double nowSeconds) {
        MathGuards.requireNonNull(state, "state");
        Map<String, Double> out = new LinkedHashMap<>();
        for (String name : state.topics().keySet()) {
            out.put(name, mean(state, name, nowSeconds));
        }
        return out;
    }

    /**
     * Persists decay up to {@code nowSeconds} before adding the new observation,
     * so fresh evidence cannot resurrect long-forgotten counts.
     */
    public static void update(BanditState state, List<String> topics, boolean solved, double nowSeconds) {
        MathGuards.requireNonNull(state, "state");
        MathGuards.requireNonEmpty(topics, "topics");
        MathGuards.requireFinite(nowSeconds, "nowSeconds");
        for (String name : topics) {
            TopicState ts = state.topic(name);
            DecayedCounts decayed = decayedCounts(state, name, nowSeconds);
            ts.setAlpha(decayed.alpha());
            ts.setBeta(decayed.beta());
            ts.recordAttempt(solved, nowSeconds);
        }
    }

    /**
     * Computes mastery change on a problem's weakest topic caused by an attempt,
     * clipped to {@code [-1, 1]}, matching the reward definition in {@code bandit.py}.
     */
    public static double computeMasteryReward(
            BanditState state, List<String> topics, boolean solved, double nowSeconds) {
        double worstBefore = Double.POSITIVE_INFINITY;
        String weakest = null;
        for (String topic : topics) {
            double m = mean(state, topic, nowSeconds);
            if (m < worstBefore) {
                worstBefore = m;
                weakest = topic;
            }
        }
        if (weakest == null) {
            throw new IllegalArgumentException("topics must be non-empty");
        }
        DecayedCounts decayed = decayedCounts(state, weakest, nowSeconds);
        double aAfter = decayed.alpha() + (solved ? 1.0 : 0.0);
        double bAfter = decayed.beta() + (solved ? 0.0 : 1.0);
        double afterMean = aAfter / (aAfter + bAfter);
        return MathGuards.clamp(afterMean - worstBefore, -1.0, 1.0);
    }

    /**
     * Rebuilds per-topic mastery from the append-only attempt log up to {@code uptoTs}.
     */
    public static Map<String, Double> replay(
            List<AttemptRecord> entries, double uptoTs, Double halfLifeDays) {
        MathGuards.requireNonNull(entries, "entries");
        MathGuards.requireFinite(uptoTs, "uptoTs");
        double hl = halfLifeDays == null ? HALF_LIFE_DAYS : MathGuards.requirePositive(halfLifeDays, "halfLifeDays");
        BanditState temp = new BanditState(hl, BanditState.DEFAULT_REVIEW_INTERVAL_DAYS);
        for (AttemptRecord entry : entries) {
            if (entry.timestampSeconds() <= uptoTs) {
                update(temp, entry.topics(), entry.solved(), entry.timestampSeconds());
            }
        }
        return masteryMap(temp, uptoTs);
    }
}
