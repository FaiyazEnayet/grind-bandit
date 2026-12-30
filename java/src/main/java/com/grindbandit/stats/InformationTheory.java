package com.grindbandit.stats;

import com.grindbandit.math.MathGuards;

/**
 * Information-theoretic divergences and entropies for comparing policy
 * action distributions, propensities, and feature drift.
 */
public final class InformationTheory {

    private static final double EPS = 1e-12;

    private InformationTheory() {
    }

    public static double shannonEntropy(double[] probs) {
        MathGuards.requireProbabilities(probs, "probs");
        double h = 0.0;
        for (double p : probs) {
            if (p > 0.0) {
                h -= p * Math.log(p);
            }
        }
        return h;
    }

    public static double shannonEntropyBits(double[] probs) {
        return shannonEntropy(probs) / Math.log(2.0);
    }

    public static double normalizedEntropy(double[] probs) {
        MathGuards.requireProbabilities(probs, "probs");
        if (probs.length <= 1) {
            return 0.0;
        }
        return MathGuards.clamp(shannonEntropy(probs) / Math.log(probs.length), 0.0, 1.0);
    }

    public static double klDivergence(double[] p, double[] q) {
        MathGuards.requireSameLength(p, q, "p", "q");
        double kl = 0.0;
        for (int i = 0; i < p.length; i++) {
            double pi = MathGuards.requireNonNegative(p[i], "p[" + i + "]");
            double qi = MathGuards.requireNonNegative(q[i], "q[" + i + "]");
            if (pi > 0.0) {
                kl += pi * Math.log(pi / Math.max(qi, EPS));
            }
        }
        return Math.max(0.0, kl);
    }

    public static double jensenShannonDivergence(double[] p, double[] q) {
        MathGuards.requireSameLength(p, q, "p", "q");
        double[] m = new double[p.length];
        for (int i = 0; i < p.length; i++) {
            m[i] = 0.5 * (MathGuards.requireNonNegative(p[i], "p[" + i + "]")
                    + MathGuards.requireNonNegative(q[i], "q[" + i + "]"));
        }
        return Math.max(0.0, 0.5 * klDivergence(p, m) + 0.5 * klDivergence(q, m));
    }

    public static double jensenShannonDistance(double[] p, double[] q) {
        return Math.sqrt(jensenShannonDivergence(p, q));
    }

    public static double totalVariationDistance(double[] p, double[] q) {
        MathGuards.requireSameLength(p, q, "p", "q");
        double sum = 0.0;
        for (int i = 0; i < p.length; i++) {
            sum += Math.abs(MathGuards.requireNonNegative(p[i], "p[" + i + "]")
                    - MathGuards.requireNonNegative(q[i], "q[" + i + "]"));
        }
        return 0.5 * sum;
    }

    public static double hellingerDistance(double[] p, double[] q) {
        MathGuards.requireSameLength(p, q, "p", "q");
        double sum = 0.0;
        for (int i = 0; i < p.length; i++) {
            double d = Math.sqrt(MathGuards.requireNonNegative(p[i], "p[" + i + "]"))
                    - Math.sqrt(MathGuards.requireNonNegative(q[i], "q[" + i + "]"));
            sum += d * d;
        }
        return MathGuards.clamp(Math.sqrt(0.5 * sum), 0.0, 1.0);
    }

    public static double renyiDivergence(double[] p, double[] q, double alpha) {
        MathGuards.requireSameLength(p, q, "p", "q");
        MathGuards.requirePositive(alpha, "alpha");
        if (Math.abs(alpha - 1.0) < 1e-9) {
            return klDivergence(p, q);
        }
        double sum = 0.0;
        for (int i = 0; i < p.length; i++) {
            double pi = MathGuards.requireNonNegative(p[i], "p[" + i + "]");
            double qi = Math.max(MathGuards.requireNonNegative(q[i], "q[" + i + "]"), EPS);
            if (pi > 0.0) {
                sum += Math.pow(pi, alpha) * Math.pow(qi, 1.0 - alpha);
            }
        }
        if (sum <= 0.0) {
            return Double.POSITIVE_INFINITY;
        }
        return Math.max(0.0, Math.log(sum) / (alpha - 1.0));
    }

    public static double chiSquaredDivergence(double[] p, double[] q) {
        MathGuards.requireSameLength(p, q, "p", "q");
        double sum = 0.0;
        for (int i = 0; i < p.length; i++) {
            double pi = MathGuards.requireNonNegative(p[i], "p[" + i + "]");
            double qi = Math.max(MathGuards.requireNonNegative(q[i], "q[" + i + "]"), EPS);
            double d = pi - qi;
            sum += (d * d) / qi;
        }
        return Math.max(0.0, sum);
    }

    /**
     * Discrete mutual information I(X; Y) from a non-negative joint count matrix.
     */
    public static double mutualInformation(double[][] jointCounts) {
        MathGuards.requireNonNull(jointCounts, "jointCounts");
        int rows = jointCounts.length;
        if (rows == 0 || jointCounts[0].length == 0) {
            throw new IllegalArgumentException("jointCounts must be non-empty");
        }
        int cols = jointCounts[0].length;
        double total = 0.0;
        double[] rowSum = new double[rows];
        double[] colSum = new double[cols];
        for (int r = 0; r < rows; r++) {
            if (jointCounts[r].length != cols) {
                throw new IllegalArgumentException("Ragged joint count matrix at row " + r);
            }
            for (int c = 0; c < cols; c++) {
                double v = MathGuards.requireNonNegative(jointCounts[r][c], "jointCounts");
                rowSum[r] += v;
                colSum[c] += v;
                total += v;
            }
        }
        if (total <= 0.0) {
            return 0.0;
        }
        double mi = 0.0;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                double v = jointCounts[r][c];
                if (v > 0.0) {
                    double pxy = v / total;
                    double px = rowSum[r] / total;
                    double py = colSum[c] / total;
                    mi += pxy * Math.log(pxy / (px * py));
                }
            }
        }
        return Math.max(0.0, mi);
    }

    /**
     * Population Stability Index (PSI) between expected and actual binned distributions.
     */
    public static double populationStabilityIndex(double[] expected, double[] actual) {
        MathGuards.requireSameLength(expected, actual, "expected", "actual");
        double psi = 0.0;
        for (int i = 0; i < expected.length; i++) {
            double e = Math.max(MathGuards.requireNonNegative(expected[i], "expected[" + i + "]"), EPS);
            double a = Math.max(MathGuards.requireNonNegative(actual[i], "actual[" + i + "]"), EPS);
            psi += (a - e) * Math.log(a / e);
        }
        return Math.max(0.0, psi);
    }
}
