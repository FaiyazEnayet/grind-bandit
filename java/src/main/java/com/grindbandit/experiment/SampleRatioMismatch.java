package com.grindbandit.experiment;

/**
 * Sample Ratio Mismatch (SRM) detector using Pearson's chi-squared goodness-of-fit
 * test to flag randomization bugs and logging loss asymmetries.
 */
public final class SampleRatioMismatch {

    public static final class SrmResult {
        public final long[] observed;
        public final double[] expected;
        public final double chiSquared;
        public final int degreesOfFreedom;
        public final double pValue;
        public final boolean mismatchDetected;

        public SrmResult(
                long[] observed,
                double[] expected,
                double chiSquared,
                int degreesOfFreedom,
                double pValue,
                boolean mismatchDetected) {
            this.observed = observed.clone();
            this.expected = expected.clone();
            this.chiSquared = chiSquared;
            this.degreesOfFreedom = degreesOfFreedom;
            this.pValue = pValue;
            this.mismatchDetected = mismatchDetected;
        }
    }

    private SampleRatioMismatch() {}

    public static SrmResult test(long[] observedCounts, double[] expectedRatios, double alpha) {
        int k = observedCounts.length;
        if (k < 2 || expectedRatios.length != k) {
            throw new IllegalArgumentException("Need at least 2 groups with matching ratios");
        }
        long totalObs = 0L;
        double ratioSum = 0.0;
        for (int i = 0; i < k; i++) {
            if (observedCounts[i] < 0 || expectedRatios[i] <= 0.0) {
                throw new IllegalArgumentException("Counts must be >= 0 and ratios > 0");
            }
            totalObs += observedCounts[i];
            ratioSum += expectedRatios[i];
        }
        double[] expected = new double[k];
        double chi2 = 0.0;
        for (int i = 0; i < k; i++) {
            expected[i] = totalObs * (expectedRatios[i] / ratioSum);
            double diff = observedCounts[i] - expected[i];
            chi2 += (diff * diff) / expected[i];
        }
        int df = k - 1;
        double pVal = chiSquaredSurvival(chi2, df);
        return new SrmResult(observedCounts, expected, chi2, df, pVal, pVal < alpha);
    }

    public static SrmResult testEqualSplit(long controlCount, long treatmentCount, double alpha) {
        return test(new long[]{controlCount, treatmentCount}, new double[]{0.5, 0.5}, alpha);
    }

    private static double chiSquaredSurvival(double x, int df) {
        if (x <= 0.0) return 1.0;
        if (df == 1) {
            return erfc(Math.sqrt(x / 2.0));
        }
        if (df == 2) {
            return Math.exp(-x / 2.0);
        }
        double z = (Math.pow(x / df, 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df)))
                / Math.sqrt(2.0 / (9.0 * df));
        return 0.5 * erfc(z / Math.sqrt(2.0));
    }

    private static double erfc(double z) {
        double t = 1.0 / (1.0 + 0.5 * Math.abs(z));
        double ans = t * Math.exp(-z * z - 1.26551223
                + t * (1.00002368
                + t * (0.37409196
                + t * (0.09678418
                + t * (-0.18628806
                + t * (0.27886807
                + t * (-1.13520398
                + t * (1.48851587
                + t * (-0.82215223
                + t * 0.17087277)))))))));
        return z >= 0.0 ? ans : 2.0 - ans;
    }
}
