package com.grindbandit.bandits.slate;

import java.util.Random;

/**
 * Cascade click model where a user scans ranked items sequentially and clicks
 * the first attractive item, terminating further examination.
 */
public final class CascadeClickModel {

    private final double[] itemAttractiveness;
    private final double continuationProbability;

    public CascadeClickModel(double[] itemAttractiveness) {
        this(itemAttractiveness, 1.0);
    }

    public CascadeClickModel(double[] itemAttractiveness, double continuationProbability) {
        if (itemAttractiveness.length == 0) {
            throw new IllegalArgumentException("itemAttractiveness must be non-empty");
        }
        this.itemAttractiveness = itemAttractiveness.clone();
        this.continuationProbability = Math.max(0.0, Math.min(1.0, continuationProbability));
    }

    public double expectedReward(int[] slate) {
        double probNotClicked = 1.0;
        double expected = 0.0;
        for (int item : slate) {
            double attr = clamp01(itemAttractiveness[item]);
            expected += probNotClicked * attr;
            probNotClicked *= (1.0 - attr) * continuationProbability;
        }
        return expected;
    }

    public int sampleClickPosition(int[] slate, Random rng) {
        for (int pos = 0; pos < slate.length; pos++) {
            double attr = clamp01(itemAttractiveness[slate[pos]]);
            if (rng.nextDouble() < attr) {
                return pos;
            }
            if (rng.nextDouble() >= continuationProbability) {
                return -1;
            }
        }
        return -1;
    }

    public int[] sampleClickVector(int[] slate, Random rng) {
        int[] clicks = new int[slate.length];
        int clickedPos = sampleClickPosition(slate, rng);
        if (clickedPos >= 0) {
            clicks[clickedPos] = 1;
        }
        return clicks;
    }

    public double optimalExpectedReward(int slateSize) {
        double[] sorted = itemAttractiveness.clone();
        java.util.Arrays.sort(sorted);
        int k = Math.min(slateSize, sorted.length);
        double probNotClicked = 1.0;
        double expected = 0.0;
        for (int i = 0; i < k; i++) {
            double attr = clamp01(sorted[sorted.length - 1 - i]);
            expected += probNotClicked * attr;
            probNotClicked *= (1.0 - attr) * continuationProbability;
        }
        return expected;
    }

    private static double clamp01(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }
}
