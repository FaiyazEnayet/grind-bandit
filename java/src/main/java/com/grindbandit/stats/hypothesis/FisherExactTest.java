package com.grindbandit.stats.hypothesis;

import com.grindbandit.math.special.SpecialFunctions;

/**
 * Exact Fisher test for 2x2 contingency tables using log-factorial hypergeometric
 * probabilities to avoid overflow at moderate or large cell counts.
 */
public final class FisherExactTest {

    public static final class Result {
        public final double oddsRatio;
        public final double pValueTwoSided;
        public final double pValueLess;
        public final double pValueGreater;

        public Result(double oddsRatio, double pValueTwoSided, double pValueLess, double pValueGreater) {
            this.oddsRatio = oddsRatio;
            this.pValueTwoSided = pValueTwoSided;
            this.pValueLess = pValueLess;
            this.pValueGreater = pValueGreater;
        }
    }

    private FisherExactTest() {}

    public static Result test(int a, int b, int c, int d) {
        if (a < 0 || b < 0 || c < 0 || d < 0) {
            throw new IllegalArgumentException("Cell counts must be non-negative");
        }
        int r1 = a + b;
        int r2 = c + d;
        int c1 = a + c;
        int n = r1 + r2;
        if (n == 0) {
            return new Result(Double.NaN, 1.0, 1.0, 1.0);
        }

        double logObs = logHypergeometric(a, r1, r2, c1, n);
        int minA = Math.max(0, c1 - r2);
        int maxA = Math.min(r1, c1);

        double pLess = 0.0;
        double pGreater = 0.0;
        double pTwo = 0.0;
        for (int k = minA; k <= maxA; k++) {
            double lp = logHypergeometric(k, r1, r2, c1, n);
            double p = Math.exp(lp);
            if (k <= a) pLess += p;
            if (k >= a) pGreater += p;
            if (lp <= logObs + 1e-12) pTwo += p;
        }

        double oddsRatio;
        if (b == 0 || c == 0) {
            oddsRatio = (a == 0 || d == 0) ? Double.NaN : Double.POSITIVE_INFINITY;
        } else {
            oddsRatio = ((double) a * d) / ((double) b * c);
        }
        return new Result(oddsRatio, clamp01(pTwo), clamp01(pLess), clamp01(pGreater));
    }

    private static double logHypergeometric(int k, int r1, int r2, int c1, int n) {
        return logChoose(r1, k) + logChoose(r2, c1 - k) - logChoose(n, c1);
    }

    private static double logChoose(int n, int k) {
        if (k < 0 || k > n) return Double.NEGATIVE_INFINITY;
        return SpecialFunctions.logGamma(n + 1.0)
                - SpecialFunctions.logGamma(k + 1.0)
                - SpecialFunctions.logGamma(n - k + 1.0);
    }

    private static double clamp01(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }
}
