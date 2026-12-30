package com.grindbandit.survival;

import java.util.TreeSet;

/**
 * Two-sample Mantel-Haenszel log-rank test comparing survival distributions
 * between treatment and control cohorts.
 */
public final class LogRankTest {

    public static final class TestResult {
        public final double zStatistic;
        public final double chiSquared;
        public final double observedMinusExpected;
        public final double variance;
        public final double pValueApprox;

        public TestResult(double observedMinusExpected, double variance) {
            this.observedMinusExpected = observedMinusExpected;
            this.variance = variance;
            this.zStatistic = variance > 1e-12 ? observedMinusExpected / Math.sqrt(variance) : 0.0;
            this.chiSquared = this.zStatistic * this.zStatistic;
            this.pValueApprox = erfc(Math.abs(this.zStatistic) / Math.sqrt(2.0));
        }
    }

    private LogRankTest() {}

    public static TestResult compare(
            double[] durA, boolean[] evA, double[] durB, boolean[] evB) {
        TreeSet<Double> times = new TreeSet<>();
        for (int i = 0; i < durA.length; i++) if (evA[i]) times.add(durA[i]);
        for (int i = 0; i < durB.length; i++) if (evB[i]) times.add(durB[i]);

        double oe = 0.0;
        double var = 0.0;
        for (double t : times) {
            int nA = 0, dA = 0, nB = 0, dB = 0;
            for (int i = 0; i < durA.length; i++) {
                if (durA[i] >= t) nA++;
                if (durA[i] == t && evA[i]) dA++;
            }
            for (int i = 0; i < durB.length; i++) {
                if (durB[i] >= t) nB++;
                if (durB[i] == t && evB[i]) dB++;
            }
            int n = nA + nB;
            int d = dA + dB;
            if (n <= 1 || d == 0) continue;
            double eA = (double) nA * d / n;
            oe += (dA - eA);
            var += ((double) nA * nB * d * (n - d)) / ((double) n * n * (n - 1));
        }
        return new TestResult(oe, var);
    }

    private static double erfc(double z) {
        double t = 1.0 / (1.0 + 0.5 * Math.abs(z));
        double ans = t * Math.exp(-z * z - 1.26551223
                + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
                + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
                + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
        return z >= 0.0 ? ans : 2.0 - ans;
    }
}
