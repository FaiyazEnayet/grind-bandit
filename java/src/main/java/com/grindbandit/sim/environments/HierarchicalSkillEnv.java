package com.grindbandit.sim.environments;

import java.util.Random;

/**
 * Educational bandit environment modeling a learner practicing multiple skills
 * where prerequisite mastery boosts downstream item success probabilities.
 */
public final class HierarchicalSkillEnv {

    private final double[] mastery;
    private final int[] prerequisite;
    private final double learnRate;
    private final Random rng;

    public HierarchicalSkillEnv(int numSkills, int[] prerequisite, double learnRate, long seed) {
        this.mastery = new double[numSkills];
        this.prerequisite = prerequisite.clone();
        this.learnRate = Math.max(0.01, Math.min(1.0, learnRate));
        this.rng = new Random(seed);
        for (int i = 0; i < numSkills; i++) {
            this.mastery[i] = 0.15 + 0.05 * (i % 3);
        }
    }

    public double expectedSuccess(int skill) {
        int pre = prerequisite[skill];
        double gate = pre < 0 ? 1.0 : (0.3 + 0.7 * mastery[pre]);
        return Math.max(0.02, Math.min(0.98, mastery[skill] * gate));
    }

    public double practice(int skill) {
        double p = expectedSuccess(skill);
        boolean ok = rng.nextDouble() < p;
        double delta = ok ? learnRate * (1.0 - mastery[skill]) : 0.5 * learnRate * (1.0 - mastery[skill]);
        mastery[skill] = Math.min(1.0, mastery[skill] + delta);
        return ok ? 1.0 : 0.0;
    }

    public double[] masterySnapshot() {
        return mastery.clone();
    }

    public double averageMastery() {
        double s = 0.0;
        for (double m : mastery) s += m;
        return mastery.length == 0 ? 0.0 : s / mastery.length;
    }
}
