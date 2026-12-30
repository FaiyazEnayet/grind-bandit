package com.grindbandit.sim.environments;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Random;

/**
 * Simulates a bandit environment where binary conversions arrive after a stochastic
 * geometric delay, enabling testing of delayed-feedback learning and censoring bias.
 */
public final class DelayedConversionEnv {

    public static final class ConversionEvent {
        public final int decisionStep;
        public final int arrivalStep;
        public final int action;
        public final double reward;

        public ConversionEvent(int decisionStep, int arrivalStep, int action, double reward) {
            this.decisionStep = decisionStep;
            this.arrivalStep = arrivalStep;
            this.action = action;
            this.reward = reward;
        }
    }

    private final double[] trueMeans;
    private final double delayProb;
    private final Random rng;
    private final List<ConversionEvent> inFlight = new ArrayList<>();
    private int currentStep;

    public DelayedConversionEnv(double[] trueMeans, double delayProb, long seed) {
        this.trueMeans = trueMeans.clone();
        this.delayProb = Math.max(0.01, Math.min(1.0, delayProb));
        this.rng = new Random(seed);
    }

    public List<ConversionEvent> step(int action) {
        double reward = rng.nextDouble() < trueMeans[action] ? 1.0 : 0.0;
        int delay = sampleGeometricDelay();
        inFlight.add(new ConversionEvent(currentStep, currentStep + delay, action, reward));

        List<ConversionEvent> arrived = new ArrayList<>();
        Iterator<ConversionEvent> it = inFlight.iterator();
        while (it.hasNext()) {
            ConversionEvent ev = it.next();
            if (ev.arrivalStep <= currentStep) {
                arrived.add(ev);
                it.remove();
            }
        }
        currentStep++;
        return arrived;
    }

    private int sampleGeometricDelay() {
        double u = Math.max(1e-12, rng.nextDouble());
        return (int) Math.floor(Math.log(u) / Math.log(1.0 - delayProb));
    }

    public int pendingCount() { return inFlight.size(); }
    public int currentStep() { return currentStep; }
}
