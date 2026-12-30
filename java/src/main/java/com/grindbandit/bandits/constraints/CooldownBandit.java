package com.grindbandit.bandits.constraints;

/**
 * Enforces minimum per-arm cooldown periods between consecutive selections
 * to prevent learner drill repetition fatigue.
 */
public final class CooldownBandit {

    private final int numArms;
    private final int cooldownSteps;
    private final int[] lastPulledStep;
    private int currentStep;

    public CooldownBandit(int numArms, int cooldownSteps) {
        this.numArms = numArms;
        this.cooldownSteps = Math.max(0, cooldownSteps);
        this.lastPulledStep = new int[numArms];
        java.util.Arrays.fill(this.lastPulledStep, -1_000_000);
    }

    public boolean isEligible(int arm) {
        return (currentStep - lastPulledStep[arm]) > cooldownSteps;
    }

    public int selectBestEligible(double[] scores) {
        int best = -1;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < numArms; a++) {
            if (isEligible(a) && scores[a] > bestScore) {
                bestScore = scores[a];
                best = a;
            }
        }
        if (best < 0) {
            for (int a = 0; a < numArms; a++) {
                if (scores[a] > bestScore) {
                    bestScore = scores[a];
                    best = a;
                }
            }
        }
        lastPulledStep[best] = currentStep;
        currentStep++;
        return best;
    }

    public int currentStep() { return currentStep; }
}
