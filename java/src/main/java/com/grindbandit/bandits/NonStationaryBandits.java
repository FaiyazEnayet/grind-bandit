package com.grindbandit.bandits;

import com.grindbandit.math.MathGuards;
import java.util.ArrayDeque;
import java.util.Deque;

/**
 * Non-stationary multi-armed bandit algorithms: Discounted UCB (Garivier and
 * Moulines 2011), Sliding-Window UCB, and CUSUM-resetting UCB.
 */
public final class NonStationaryBandits {

    private NonStationaryBandits() {
    }

    public static final class DiscountedUcb {
        private final int numArms;
        private final double gamma;
        private final double explorationB;
        private final double[] counts;
        private final double[] rewards;
        private double totalDiscounted;
        private long steps;

        public DiscountedUcb(int numArms, double gamma, double explorationB) {
            this.numArms = MathGuards.requireAtLeast(numArms, 2, "numArms");
            this.gamma = MathGuards.requireOpenInterval(gamma, 0.0, 1.0, "gamma");
            this.explorationB = MathGuards.requirePositive(explorationB, "explorationB");
            this.counts = new double[numArms];
            this.rewards = new double[numArms];
        }

        public int selectArm() {
            int best = 0;
            double bestScore = Double.NEGATIVE_INFINITY;
            double logN = Math.log(Math.max(1.0, totalDiscounted));
            for (int a = 0; a < numArms; a++) {
                if (counts[a] <= 1e-12) {
                    return a;
                }
                double mean = rewards[a] / counts[a];
                double bonus = explorationB * Math.sqrt(Math.max(0.0, logN) / counts[a]);
                double score = mean + bonus;
                if (score > bestScore) {
                    bestScore = score;
                    best = a;
                }
            }
            return best;
        }

        public void update(int arm, double reward) {
            if (arm < 0 || arm >= numArms) {
                throw new IndexOutOfBoundsException("arm=" + arm);
            }
            MathGuards.requireFinite(reward, "reward");
            for (int a = 0; a < numArms; a++) {
                counts[a] *= gamma;
                rewards[a] *= gamma;
            }
            counts[arm] += 1.0;
            rewards[arm] += reward;
            totalDiscounted = totalDiscounted * gamma + 1.0;
            steps++;
        }

        public double[] estimatedMeans() {
            double[] out = new double[numArms];
            for (int a = 0; a < numArms; a++) {
                out[a] = counts[a] > 1e-12 ? rewards[a] / counts[a] : 0.0;
            }
            return out;
        }

        public long steps() {
            return steps;
        }
    }

    public static final class SlidingWindowUcb {
        private record Pull(int arm, double reward) {
        }

        private final int numArms;
        private final int windowSize;
        private final double explorationB;
        private final Deque<Pull> window = new ArrayDeque<>();
        private final int[] counts;
        private final double[] sums;
        private long steps;

        public SlidingWindowUcb(int numArms, int windowSize, double explorationB) {
            this.numArms = MathGuards.requireAtLeast(numArms, 2, "numArms");
            this.windowSize = MathGuards.requirePositiveInt(windowSize, "windowSize");
            this.explorationB = MathGuards.requirePositive(explorationB, "explorationB");
            this.counts = new int[numArms];
            this.sums = new double[numArms];
        }

        public int selectArm() {
            int n = Math.max(1, window.size());
            double logN = Math.log(n);
            int best = 0;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (int a = 0; a < numArms; a++) {
                if (counts[a] == 0) {
                    return a;
                }
                double mean = sums[a] / counts[a];
                double bonus = explorationB * Math.sqrt(Math.max(0.0, logN) / counts[a]);
                double score = mean + bonus;
                if (score > bestScore) {
                    bestScore = score;
                    best = a;
                }
            }
            return best;
        }

        public void update(int arm, double reward) {
            if (arm < 0 || arm >= numArms) {
                throw new IndexOutOfBoundsException("arm=" + arm);
            }
            MathGuards.requireFinite(reward, "reward");
            window.addLast(new Pull(arm, reward));
            counts[arm]++;
            sums[arm] += reward;
            if (window.size() > windowSize) {
                Pull old = window.removeFirst();
                counts[old.arm()]--;
                sums[old.arm()] -= old.reward();
            }
            steps++;
        }

        public int windowFill() {
            return window.size();
        }

        public long steps() {
            return steps;
        }
    }

    /**
     * UCB1 paired with per-arm two-sided Page-Hinkley/CUSUM drift detectors that
     * reset an arm's statistics when a sustained shift exceeds {@code threshold}.
     */
    public static final class CusumResetUcb {
        private final int numArms;
        private final double driftSlack;
        private final double threshold;
        private final double explorationC;
        private final int[] counts;
        private final double[] sums;
        private final double[] gPos;
        private final double[] gNeg;
        private final int[] resets;
        private long totalSteps;

        public CusumResetUcb(int numArms, double driftSlack, double threshold, double explorationC) {
            this.numArms = MathGuards.requireAtLeast(numArms, 2, "numArms");
            this.driftSlack = MathGuards.requireNonNegative(driftSlack, "driftSlack");
            this.threshold = MathGuards.requirePositive(threshold, "threshold");
            this.explorationC = MathGuards.requirePositive(explorationC, "explorationC");
            this.counts = new int[numArms];
            this.sums = new double[numArms];
            this.gPos = new double[numArms];
            this.gNeg = new double[numArms];
            this.resets = new int[numArms];
        }

        public int selectArm() {
            int total = 0;
            for (int c : counts) {
                total += c;
            }
            double logT = Math.log(Math.max(1, total));
            int best = 0;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (int a = 0; a < numArms; a++) {
                if (counts[a] == 0) {
                    return a;
                }
                double mean = sums[a] / counts[a];
                double score = mean + explorationC * Math.sqrt(Math.max(0.0, logT) / counts[a]);
                if (score > bestScore) {
                    bestScore = score;
                    best = a;
                }
            }
            return best;
        }

        public boolean update(int arm, double reward) {
            if (arm < 0 || arm >= numArms) {
                throw new IndexOutOfBoundsException("arm=" + arm);
            }
            MathGuards.requireFinite(reward, "reward");
            totalSteps++;
            if (counts[arm] >= 5) {
                double mean = sums[arm] / counts[arm];
                double diff = reward - mean;
                gPos[arm] = Math.max(0.0, gPos[arm] + diff - driftSlack);
                gNeg[arm] = Math.max(0.0, gNeg[arm] - diff - driftSlack);
                if (gPos[arm] > threshold || gNeg[arm] > threshold) {
                    counts[arm] = 1;
                    sums[arm] = reward;
                    gPos[arm] = 0.0;
                    gNeg[arm] = 0.0;
                    resets[arm]++;
                    return true;
                }
            }
            counts[arm]++;
            sums[arm] += reward;
            return false;
        }

        public int resetCount(int arm) {
            return resets[arm];
        }

        public int totalResets() {
            int s = 0;
            for (int r : resets) {
                s += r;
            }
            return s;
        }

        public long steps() {
            return totalSteps;
        }
    }
}
