package com.grindbandit.stats.hypothesis;

/**
 * Sample skewness, excess kurtosis, Jarque-Bera normality statistic,
 * and D'Agostino-style tail diagnostics for residual auditing.
 */
public final class NormalityDiagnostics {

    public static final class Report {
        public final int count;
        public final double mean;
        public final double stdDev;
        public final double skewness;
        public final double excessKurtosis;
        public final double jarqueBera;
        public final double pValue;

        public Report(int count, double mean, double stdDev, double skewness,
                      double excessKurtosis, double jarqueBera, double pValue) {
            this.count = count;
            this.mean = mean;
            this.stdDev = stdDev;
            this.skewness = skewness;
            this.excessKurtosis = excessKurtosis;
            this.jarqueBera = jarqueBera;
            this.pValue = pValue;
        }
    }

    private NormalityDiagnostics() {}

    public static Report analyze(double[] values) {
        if (values == null || values.length < 4) {
            throw new IllegalArgumentException("At least 4 observations are required");
        }
        int n = values.length;
        double sum = 0.0;
        for (double v : values) sum += v;
        double mean = sum / n;

        double m2 = 0.0;
        double m3 = 0.0;
        double m4 = 0.0;
        for (double v : values) {
            double d = v - mean;
            double d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        m2 /= n;
        m3 /= n;
        m4 /= n;

        double std = Math.sqrt(m2);
        if (std <= 1e-15) {
            return new Report(n, mean, 0.0, 0.0, 0.0, 0.0, 1.0);
        }
        double skew = m3 / (m2 * std);
        double excessKurt = (m4 / (m2 * m2)) - 3.0;
        double jb = (n / 6.0) * (skew * skew + 0.25 * excessKurt * excessKurt);
        double pVal = ChiSquaredTest.upperTailChiSquared(jb, 2);
        return new Report(n, mean, Math.sqrt(m2 * n / (n - 1.0)), skew, excessKurt, jb, pVal);
    }

    /**
     * Checks whether sample kurtosis and skewness fall within typical Gaussian tolerances.
     */
    public static boolean looksApproximatelyNormal(double[] values, double alpha) {
        Report r = analyze(values);
        return r.pValue >= alpha;
    }
}
