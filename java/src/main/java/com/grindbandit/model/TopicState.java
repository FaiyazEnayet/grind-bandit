package com.grindbandit.model;

import com.grindbandit.math.MathGuards;

/**
 * Per-topic Beta-Bernoulli posterior state matching {@code mastery.py}.
 * New topics start at the uniform Beta(1, 1) prior (50 percent mastery).
 */
public final class TopicState {

    private double alpha;
    private double beta;
    private int attempts;
    private int solved;
    private Double lastTs;

    public TopicState() {
        this(1.0, 1.0, 0, 0, null);
    }

    public TopicState(double alpha, double beta, int attempts, int solved, Double lastTs) {
        this.alpha = MathGuards.requirePositive(alpha, "alpha");
        this.beta = MathGuards.requirePositive(beta, "beta");
        if (attempts < 0 || solved < 0 || solved > attempts) {
            throw new IllegalArgumentException(
                    "Invalid topic counts: attempts=" + attempts + ", solved=" + solved);
        }
        this.attempts = attempts;
        this.solved = solved;
        if (lastTs != null) {
            MathGuards.requireFinite(lastTs, "lastTs");
        }
        this.lastTs = lastTs;
    }

    public double alpha() {
        return alpha;
    }

    public double beta() {
        return beta;
    }

    public int attempts() {
        return attempts;
    }

    public int solved() {
        return solved;
    }

    public Double lastTs() {
        return lastTs;
    }

    public void setAlpha(double alpha) {
        this.alpha = MathGuards.requirePositive(alpha, "alpha");
    }

    public void setBeta(double beta) {
        this.beta = MathGuards.requirePositive(beta, "beta");
    }

    public void recordAttempt(boolean isSolved, double timestamp) {
        MathGuards.requireFinite(timestamp, "timestamp");
        if (isSolved) {
            this.alpha += 1.0;
            this.solved += 1;
        } else {
            this.beta += 1.0;
        }
        this.attempts += 1;
        this.lastTs = timestamp;
    }

    public double mean() {
        return alpha / (alpha + beta);
    }

    public TopicState copy() {
        return new TopicState(alpha, beta, attempts, solved, lastTs);
    }
}
