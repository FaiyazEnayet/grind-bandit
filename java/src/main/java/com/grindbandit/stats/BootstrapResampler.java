package com.grindbandit.stats;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import java.util.Arrays;
import java.util.function.ToDoubleFunction;

/**
 * Deterministic bootstrap, jackknife, and permutation resampling procedures
 * for finite-sample inference on bandit and OPE estimators.
 */
public final class BootstrapResampler {

    public record BootstrapResult(
            double estimate,
            double bootstrapMean,
            double standardError,
            double bias,
            double ciLower,
            double ciUpper,
            int iterations,
            String method) {
    }

    private BootstrapResampler() {
    }

    public static BootstrapResult percentile(
            double[] data,
            ToDoubleFunction<double[]> statistic,
            int iterations,
            double alpha,
            long seed) {
        MathGuards.requireNonEmpty(data, "data");
        MathGuards.requireNonNull(statistic, "statistic");
        MathGuards.requireAtLeast(iterations, 10, "iterations");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");

        double observed = statistic.applyAsDouble(data);
        double[] reps = resampleDistribution(data, statistic, iterations, seed);
        double bMean = DescriptiveStats.mean(reps);
        double se = DescriptiveStats.sampleStdDev(reps);
        double[] sorted = reps.clone();
        Arrays.sort(sorted);
        double lo = DescriptiveStats.percentileSorted(sorted, 100.0 * (0.5 * alpha));
        double hi = DescriptiveStats.percentileSorted(sorted, 100.0 * (1.0 - 0.5 * alpha));
        return new BootstrapResult(observed, bMean, se, bMean - observed, lo, hi, iterations, "percentile");
    }

    /**
     * Bias-corrected and accelerated (BCa) bootstrap confidence interval.
     */
    public static BootstrapResult bca(
            double[] data,
            ToDoubleFunction<double[]> statistic,
            int iterations,
            double alpha,
            long seed) {
        MathGuards.requireNonEmpty(data, "data");
        MathGuards.requireNonNull(statistic, "statistic");
        MathGuards.requireAtLeast(iterations, 20, "iterations");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        if (data.length < 3) {
            return percentile(data, statistic, iterations, alpha, seed);
        }

        double observed = statistic.applyAsDouble(data);
        double[] reps = resampleDistribution(data, statistic, iterations, seed);
        double bMean = DescriptiveStats.mean(reps);
        double se = DescriptiveStats.sampleStdDev(reps);

        int lessCount = 0;
        for (double r : reps) {
            if (r < observed) {
                lessCount++;
            }
        }
        double propLess = MathGuards.clamp((double) lessCount / iterations, 1e-6, 1.0 - 1e-6);
        double z0 = SpecialFunctions.normInv(propLess);

        double accel = jackknifeAcceleration(data, statistic);
        double zLow = SpecialFunctions.normInv(0.5 * alpha);
        double zHigh = SpecialFunctions.normInv(1.0 - 0.5 * alpha);
        double a1 = bcaAlpha(z0, zLow, accel);
        double a2 = bcaAlpha(z0, zHigh, accel);

        double[] sorted = reps.clone();
        Arrays.sort(sorted);
        double lo = DescriptiveStats.percentileSorted(sorted, 100.0 * a1);
        double hi = DescriptiveStats.percentileSorted(sorted, 100.0 * a2);
        return new BootstrapResult(observed, bMean, se, bMean - observed, lo, hi, iterations, "bca");
    }

    private static double bcaAlpha(double z0, double z, double a) {
        double denom = 1.0 - a * (z0 + z);
        if (Math.abs(denom) < 1e-9) {
            return SpecialFunctions.normCdf(z);
        }
        return MathGuards.clamp(SpecialFunctions.normCdf(z0 + (z0 + z) / denom), 1e-6, 1.0 - 1e-6);
    }

    private static double jackknifeAcceleration(double[] data, ToDoubleFunction<double[]> statistic) {
        int n = data.length;
        double[] loo = new double[n];
        double[] buf = new double[n - 1];
        for (int i = 0; i < n; i++) {
            int pos = 0;
            for (int j = 0; j < n; j++) {
                if (j != i) {
                    buf[pos++] = data[j];
                }
            }
            loo[i] = statistic.applyAsDouble(buf);
        }
        double meanLoo = DescriptiveStats.mean(loo);
        double num = 0.0;
        double den = 0.0;
        for (double v : loo) {
            double d = meanLoo - v;
            num += d * d * d;
            den += d * d;
        }
        if (den <= 1e-18) {
            return 0.0;
        }
        return num / (6.0 * Math.pow(den, 1.5));
    }

    /**
     * Leave-one-out jackknife bias and standard error estimate.
     */
    public static BootstrapResult jackknife(double[] data, ToDoubleFunction<double[]> statistic, double alpha) {
        MathGuards.requireNonEmpty(data, "data");
        MathGuards.requireNonNull(statistic, "statistic");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        int n = data.length;
        if (n < 2) {
            throw new IllegalArgumentException("jackknife requires at least 2 observations");
        }
        double observed = statistic.applyAsDouble(data);
        double[] loo = new double[n];
        double[] buf = new double[n - 1];
        for (int i = 0; i < n; i++) {
            int pos = 0;
            for (int j = 0; j < n; j++) {
                if (j != i) {
                    buf[pos++] = data[j];
                }
            }
            loo[i] = statistic.applyAsDouble(buf);
        }
        double meanLoo = DescriptiveStats.mean(loo);
        double sumSq = 0.0;
        for (double v : loo) {
            double d = v - meanLoo;
            sumSq += d * d;
        }
        double se = Math.sqrt(((double) (n - 1) / n) * sumSq);
        double bias = (n - 1.0) * (meanLoo - observed);
        double z = SpecialFunctions.normInv(1.0 - 0.5 * alpha);
        return new BootstrapResult(
                observed,
                meanLoo,
                se,
                bias,
                observed - z * se,
                observed + z * se,
                n,
                "jackknife");
    }

    /**
     * Two-sample permutation p-value for difference in means (two-sided).
     */
    public static double permutationTestMeanDiff(double[] a, double[] b, int iterations, long seed) {
        MathGuards.requireNonEmpty(a, "a");
        MathGuards.requireNonEmpty(b, "b");
        MathGuards.requireAtLeast(iterations, 10, "iterations");
        double observed = Math.abs(DescriptiveStats.mean(a) - DescriptiveStats.mean(b));
        int n1 = a.length;
        int n = n1 + b.length;
        double[] pool = new double[n];
        System.arraycopy(a, 0, pool, 0, n1);
        System.arraycopy(b, 0, pool, n1, b.length);

        DeterministicRng rng = new DeterministicRng(seed);
        int extreme = 0;
        for (int it = 0; it < iterations; it++) {
            for (int i = n - 1; i > 0; i--) {
                int j = rng.nextInt(i + 1);
                double tmp = pool[i];
                pool[i] = pool[j];
                pool[j] = tmp;
            }
            double s1 = 0.0;
            for (int i = 0; i < n1; i++) {
                s1 += pool[i];
            }
            double s2 = 0.0;
            for (int i = n1; i < n; i++) {
                s2 += pool[i];
            }
            double diff = Math.abs(s1 / n1 - s2 / b.length);
            if (diff >= observed - 1e-15) {
                extreme++;
            }
        }
        return (extreme + 1.0) / (iterations + 1.0);
    }

    public static double[] resampleDistribution(
            double[] data,
            ToDoubleFunction<double[]> statistic,
            int iterations,
            long seed) {
        DeterministicRng rng = new DeterministicRng(seed);
        int n = data.length;
        double[] sample = new double[n];
        double[] reps = new double[iterations];
        for (int it = 0; it < iterations; it++) {
            for (int i = 0; i < n; i++) {
                sample[i] = data[rng.nextInt(n)];
            }
            reps[it] = statistic.applyAsDouble(sample);
        }
        return reps;
    }
}
