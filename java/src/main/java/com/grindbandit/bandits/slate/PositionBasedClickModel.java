package com.grindbandit.bandits.slate;

import java.util.Random;

/**
 * Position-Based Click Model (PBM) for slate and ranking bandit simulations,
 * decomposing click probability into item attractiveness and slot examination.
 */
public final class PositionBasedClickModel {

    private final double[] examinationProbabilities;
    private final double[] itemAttractiveness;

    public PositionBasedClickModel(double[] examinationProbabilities, double[] itemAttractiveness) {
        if (examinationProbabilities.length == 0 || itemAttractiveness.length == 0) {
            throw new IllegalArgumentException("Probabilities arrays must be non-empty");
        }
        this.examinationProbabilities = examinationProbabilities.clone();
        this.itemAttractiveness = itemAttractiveness.clone();
    }

    public int slateSize() {
        return examinationProbabilities.length;
    }

    public int catalogSize() {
        return itemAttractiveness.length;
    }

    public double clickProbability(int itemId, int position) {
        return clamp01(itemAttractiveness[itemId] * examinationProbabilities[position]);
    }

    public double expectedClicks(int[] slate) {
        int len = Math.min(slate.length, examinationProbabilities.length);
        double total = 0.0;
        for (int pos = 0; pos < len; pos++) {
            total += clickProbability(slate[pos], pos);
        }
        return total;
    }

    public int[] sampleClicks(int[] slate, Random rng) {
        int len = Math.min(slate.length, examinationProbabilities.length);
        int[] clicks = new int[len];
        for (int pos = 0; pos < len; pos++) {
            clicks[pos] = rng.nextDouble() < clickProbability(slate[pos], pos) ? 1 : 0;
        }
        return clicks;
    }

    public double optimalExpectedClicks() {
        double[] sortedAttr = itemAttractiveness.clone();
        double[] sortedExam = examinationProbabilities.clone();
        java.util.Arrays.sort(sortedAttr);
        java.util.Arrays.sort(sortedExam);
        int len = Math.min(sortedAttr.length, sortedExam.length);
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += sortedAttr[sortedAttr.length - 1 - i] * sortedExam[sortedExam.length - 1 - i];
        }
        return sum;
    }

    public static double[] powerLawExaminations(int slateSize, double decayExponent) {
        double[] exam = new double[slateSize];
        for (int i = 0; i < slateSize; i++) {
            exam[i] = 1.0 / Math.pow(i + 1.0, decayExponent);
        }
        return exam;
    }

    private static double clamp01(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }
}
