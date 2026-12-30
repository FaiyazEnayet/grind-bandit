package com.grindbandit.bandits.slate;

import java.util.Arrays;
import java.util.Random;

/**
 * Beta-Bernoulli Thompson Sampling algorithm for top-K slate selection
 * with position-weighted or cascade click updates.
 */
public final class SlateThompsonSampling {

    private final int numItems;
    private final int slateSize;
    private final double[] alpha;
    private final double[] beta;
    private final Random rng;

    public SlateThompsonSampling(int numItems, int slateSize, double priorAlpha, double priorBeta, long seed) {
        if (numItems <= 0 || slateSize <= 0 || slateSize > numItems) {
            throw new IllegalArgumentException("Invalid numItems/slateSize");
        }
        this.numItems = numItems;
        this.slateSize = slateSize;
        this.alpha = new double[numItems];
        this.beta = new double[numItems];
        Arrays.fill(this.alpha, priorAlpha);
        Arrays.fill(this.beta, priorBeta);
        this.rng = new Random(seed);
    }

    public int[] selectSlate() {
        double[] samples = new double[numItems];
        Integer[] order = new Integer[numItems];
        for (int i = 0; i < numItems; i++) {
            samples[i] = sampleBeta(alpha[i], beta[i]);
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Double.compare(samples[b], samples[a]));
        int[] slate = new int[slateSize];
        for (int i = 0; i < slateSize; i++) {
            slate[i] = order[i];
        }
        return slate;
    }

    public void updatePbm(int[] slate, int[] clicks, double[] examinationProbs) {
        int len = Math.min(slate.length, clicks.length);
        for (int pos = 0; pos < len; pos++) {
            int item = slate[pos];
            double weight = pos < examinationProbs.length ? examinationProbs[pos] : 1.0;
            if (clicks[pos] == 1) {
                alpha[item] += 1.0;
            } else {
                beta[item] += weight;
            }
        }
    }

    public void updateCascade(int[] slate, int clickedPosition) {
        int limit = clickedPosition >= 0 ? clickedPosition : slate.length - 1;
        for (int pos = 0; pos <= limit && pos < slate.length; pos++) {
            int item = slate[pos];
            if (pos == clickedPosition) {
                alpha[item] += 1.0;
            } else {
                beta[item] += 1.0;
            }
        }
    }

    public double[] posteriorMeans() {
        double[] means = new double[numItems];
        for (int i = 0; i < numItems; i++) {
            means[i] = alpha[i] / (alpha[i] + beta[i]);
        }
        return means;
    }

    private double sampleBeta(double a, double b) {
        double x = sampleGamma(a);
        double y = sampleGamma(b);
        return (x + y) > 0.0 ? x / (x + y) : 0.5;
    }

    private double sampleGamma(double shape) {
        if (shape < 1.0) {
            return sampleGamma(shape + 1.0) * Math.pow(rng.nextDouble(), 1.0 / shape);
        }
        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.sqrt(9.0 * d);
        while (true) {
            double x;
            double v;
            do {
                x = rng.nextGaussian();
                v = 1.0 + c * x;
            } while (v <= 0.0);
            v = v * v * v;
            double u = rng.nextDouble();
            if (u < 1.0 - 0.0331 * x * x * x * x) {
                return d * v;
            }
            if (Math.log(u) < 0.5 * x * x + d * (1.0 - v + Math.log(v))) {
                return d * v;
            }
        }
    }
}
