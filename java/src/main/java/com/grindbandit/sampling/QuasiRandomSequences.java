package com.grindbandit.sampling;

import java.util.Random;

/**
 * Low-discrepancy and variance-reduced sampling designs: Halton sequence,
 * Latin Hypercube Sampling (LHS), and stratified uniform draws.
 */
public final class QuasiRandomSequences {

    private static final int[] PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};

    private QuasiRandomSequences() {}

    public static double radicalInverse(int index, int base) {
        double result = 0.0;
        double f = 1.0 / base;
        int i = index;
        while (i > 0) {
            result += f * (i % base);
            i /= base;
            f /= base;
        }
        return result;
    }

    public static double[][] halton(int count, int dimensions) {
        if (dimensions > PRIMES.length) {
            throw new IllegalArgumentException("Max supported dimensions: " + PRIMES.length);
        }
        double[][] samples = new double[count][dimensions];
        for (int i = 0; i < count; i++) {
            for (int d = 0; d < dimensions; d++) {
                samples[i][d] = radicalInverse(i + 1, PRIMES[d]);
            }
        }
        return samples;
    }

    public static double[][] latinHypercube(int count, int dimensions, long seed) {
        Random rng = new Random(seed);
        double[][] samples = new double[count][dimensions];
        for (int d = 0; d < dimensions; d++) {
            int[] perm = new int[count];
            for (int i = 0; i < count; i++) perm[i] = i;
            for (int i = count - 1; i > 0; i--) {
                int j = rng.nextInt(i + 1);
                int tmp = perm[i];
                perm[i] = perm[j];
                perm[j] = tmp;
            }
            for (int i = 0; i < count; i++) {
                samples[i][d] = (perm[i] + rng.nextDouble()) / count;
            }
        }
        return samples;
    }
}
