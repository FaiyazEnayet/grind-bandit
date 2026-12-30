package com.grindbandit.model;

import com.grindbandit.math.MathGuards;

/**
 * Per-problem practice history used for spaced-review eligibility and novelty checks.
 */
public final class ProblemState {

    private int attempts;
    private int solved;
    private boolean everSolved;
    private Double lastTs;

    public ProblemState() {
        this(0, 0, false, null);
    }

    public ProblemState(int attempts, int solved, boolean everSolved, Double lastTs) {
        if (attempts < 0 || solved < 0 || solved > attempts) {
            throw new IllegalArgumentException(
                    "Invalid problem counts: attempts=" + attempts + ", solved=" + solved);
        }
        this.attempts = attempts;
        this.solved = solved;
        this.everSolved = everSolved || solved > 0;
        if (lastTs != null) {
            MathGuards.requireFinite(lastTs, "lastTs");
        }
        this.lastTs = lastTs;
    }

    public int attempts() {
        return attempts;
    }

    public int solved() {
        return solved;
    }

    public boolean everSolved() {
        return everSolved;
    }

    public Double lastTs() {
        return lastTs;
    }

    public void recordAttempt(boolean isSolved, double timestamp) {
        MathGuards.requireFinite(timestamp, "timestamp");
        this.attempts += 1;
        if (isSolved) {
            this.solved += 1;
            this.everSolved = true;
        }
        this.lastTs = timestamp;
    }

    public ProblemState copy() {
        return new ProblemState(attempts, solved, everSolved, lastTs);
    }
}
