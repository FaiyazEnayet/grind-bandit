package com.grindbandit.prob;

import java.util.Random;

/**
 * Dirichlet distribution sampling and log-density evaluation for Bayesian
 * categorical policies and multinomial bandit priors.
 */
public final class DirichletDistribution {

    private final double[] alpha;

    public DirichletDistribution(double[] alpha) {
        if (alpha == null || alpha.length == 0) {
            throw new IllegalArgumentException("alpha must be non-empty");
        }
        this.alpha = alpha.clone();
        for (double a : this.alpha) {
            if (a <= 0.0) {
                throw new IllegalArgumentException("All alpha parameters must be positive");
            }
        }
    }

    public double[] sample(Random rng) {
        int k = alpha.length;
        double[] out = new double[k];
        double sum = 0.0;
        for (int i = 0; i < k; i++) {
            double g = sampleGamma(alpha[i], rng);
            out[i] = g;
            sum += g;
        }
        for (int i = 0; i < k; i++) {
            out[i] /= sum;
        }
        return out;
    }

    public double[] mean() {
        double sum = 0.0;
        for (double a : alpha) sum += a;
        double[] m = new double[alpha.length];
        for (int i = 0; i < alpha.length; i++) {
            m[i] = alpha[i] / sum;
        }
        return m;
    }

    private static double sampleGamma(double shape, Random rng) {
        if (shape < 1.0) {
            return sampleGamma(shape + 1.0, rng) * Math.pow(Math.max(1e-12, rng.nextDouble()), 1.0 / shape);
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
