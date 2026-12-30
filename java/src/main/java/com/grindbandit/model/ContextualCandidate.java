package com.grindbandit.model;

import com.grindbandit.math.VectorOps;

/**
 * One candidate action inside a contextual OPE log row.
 */
public final class ContextualCandidate {

    private final String action;
    private final double[] context;
    private final double loggingProbability;

    public ContextualCandidate(String action, double[] context, double loggingProbability) {
        this.action = action;
        this.context = context == null ? null : VectorOps.copy(context);
        this.loggingProbability = loggingProbability;
    }

    public String action() {
        return action;
    }

    public double[] context() {
        return context == null ? null : VectorOps.copy(context);
    }

    public double[] contextUnsafe() {
        return context;
    }

    public double loggingProbability() {
        return loggingProbability;
    }
}
