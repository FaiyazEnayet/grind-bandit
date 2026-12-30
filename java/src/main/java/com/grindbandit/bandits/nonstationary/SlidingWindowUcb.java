package com.grindbandit.bandits.nonstationary;

import java.util.ArrayDeque;
import java.util.Deque;

/**
 * Sliding-Window UCB (SW-UCB) bandit for piecewise-stationary reward
 * environments where older observations become stale.
 */
public final class SlidingWindowUcb {

    private record Entry(int arm, double reward) {}

    private final int numArms;
    private final int windowSize;
    private final double explorationC;
    private final Deque<Entry> window = new ArrayDeque<>();
    private final int[] counts;
    private final double[] sums;

    public SlidingWindowUcb(int numArms, int windowSize, double explorationC) {
        this.numArms = numArms;
        this.windowSize = Math.max(1, windowSize);
        this.explorationC = explorationC;
        this.counts = new int[numArms];
        this.sums = new double[numArms];
    }

    public int selectArm() {
        for (int a = 0; a < numArms; a++) {
            if (counts[a] == 0) return a;
        }
        double logN = Math.log(Math.max(2, window.size()));
        int best = 0;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < numArms; a++) {
            double mean = sums[a] / counts[a];
            double bonus = explorationC * Math.sqrt(logN / counts[a]);
            double score = mean + bonus;
            if (score > bestScore) {
                bestScore = score;
                best = a;
            }
        }
        return best;
    }

    public void update(int arm, double reward) {
        if (window.size() >= windowSize) {
            Entry old = window.pollFirst();
            counts[old.arm]--;
            sums[old.arm] -= old.reward;
        }
        window.addLast(new Entry(arm, reward));
        counts[arm]++;
        sums[arm] += reward;
    }

    public double[] windowMeans() {
        double[] m = new double[numArms];
        for (int a = 0; a < numArms; a++) {
            m[a] = counts[a] > 0 ? sums[a] / counts[a] : 0.0;
        }
        return m;
    }
}
