package com.grindbandit.math;

/**
 * Deterministic, fast, high-quality PRNG based on SplitMix64 seeding and
 * Xoshiro256**, providing reproducible uniform, normal (Box-Muller), Bernoulli,
 * categorical, and multivariate normal sampling without external dependencies.
 */
public final class DeterministicRng {

    private long s0;
    private long s1;
    private long s2;
    private long s3;
    private boolean hasSpareNormal = false;
    private double spareNormal = 0.0;

    public DeterministicRng(long seed) {
        long z = seed;
        this.s0 = splitMix64Next(z);
        z += 0x9E3779B97F4A7C15L;
        this.s1 = splitMix64Next(z);
        z += 0x9E3779B97F4A7C15L;
        this.s2 = splitMix64Next(z);
        z += 0x9E3779B97F4A7C15L;
        this.s3 = splitMix64Next(z);
    }

    private static long splitMix64Next(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    private static long rotl(long x, int k) {
        return (x << k) | (x >>> (64 - k));
    }

    public long nextLong() {
        long result = rotl(s1 * 5L, 7) * 9L;
        long t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = rotl(s3, 45);
        return result;
    }

    /**
     * Uniform double in {@code [0.0, 1.0)}.
     */
    public double nextDouble() {
        return (nextLong() >>> 11) * 0x1.0p-53;
    }

    /**
     * Uniform double in {@code (0.0, 1.0)}.
     */
    public double nextOpenDouble() {
        return ((nextLong() >>> 11) + 0.5) * 0x1.0p-53;
    }

    public double nextUniform(double lo, double hi) {
        if (lo > hi) {
            throw new IllegalArgumentException("lo must be <= hi");
        }
        return lo + (hi - lo) * nextDouble();
    }

    public int nextInt(int bound) {
        MathGuards.requirePositiveInt(bound, "bound");
        long m = (long) bound;
        long threshold = (-m) % m;
        while (true) {
            long r = nextLong() & Long.MAX_VALUE;
            long rem = r % m;
            if (r - rem + (m - 1) >= 0 || r >= threshold) {
                return (int) rem;
            }
        }
    }

    public boolean nextBernoulli(double probability) {
        MathGuards.requireProbability(probability, "probability");
        if (probability == 0.0) {
            return false;
        }
        if (probability == 1.0) {
            return true;
        }
        return nextDouble() < probability;
    }

    /**
     * Standard normal draw {@code N(0, 1)} via Box-Muller transform.
     */
    public double nextGaussian() {
        if (hasSpareNormal) {
            hasSpareNormal = false;
            return spareNormal;
        }
        double u1 = nextOpenDouble();
        double u2 = nextDouble();
        double radius = Math.sqrt(-2.0 * Math.log(u1));
        double angle = 2.0 * Math.PI * u2;
        spareNormal = radius * Math.sin(angle);
        hasSpareNormal = true;
        return radius * Math.cos(angle);
    }

    public double nextNormal(double mean, double stdDev) {
        MathGuards.requireNonNegative(stdDev, "stdDev");
        return mean + stdDev * nextGaussian();
    }

    /**
     * Draws one sample from {@code N(mean, L * L^T)} given Cholesky factor {@code L}.
     */
    public double[] nextMultivariateNormalFromCholesky(double[] mean, double[][] choleskyL) {
        int d = mean.length;
        MathGuards.requireMatchingDimension(mean, choleskyL.length, "mean");
        double[] z = new double[d];
        for (int i = 0; i < d; i++) {
            z[i] = nextGaussian();
        }
        double[] out = VectorOps.copy(mean);
        for (int i = 0; i < d; i++) {
            double[] row = choleskyL[i];
            double s = 0.0;
            for (int j = 0; j <= i; j++) {
                s += row[j] * z[j];
            }
            out[i] += s;
        }
        return out;
    }

    /**
     * Draws one sample from {@code N(mean, cov)}.
     */
    public double[] nextMultivariateNormal(double[] mean, double[][] cov) {
        double[][] l = LinearSolver.cholesky(cov);
        return nextMultivariateNormalFromCholesky(mean, l);
    }

    /**
     * Draws from a discrete distribution given non-negative weights summing to a positive total.
     */
    public int sampleCategorical(double[] probs) {
        MathGuards.requireNonEmpty(probs, "probs");
        double u = nextDouble();
        double cumulative = 0.0;
        for (int i = 0; i < probs.length; i++) {
            cumulative += probs[i];
            if (u < cumulative) {
                return i;
            }
        }
        return probs.length - 1;
    }

    public DeterministicRng fork(long offset) {
        return new DeterministicRng(splitMix64Next(nextLong() ^ offset));
    }

    public void shuffle(int[] values) {
        for (int i = values.length - 1; i > 0; i--) {
            int j = nextInt(i + 1);
            int tmp = values[i];
            values[i] = values[j];
            values[j] = tmp;
        }
    }
}
