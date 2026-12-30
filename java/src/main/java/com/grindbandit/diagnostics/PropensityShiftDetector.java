package com.grindbandit.diagnostics;

/**
 * Monitors propensity distribution shifts between reference and live traffic
 * using Population Stability Index (PSI) and Total Variation distance.
 */
public final class PropensityShiftDetector {

    public static final class ShiftReport {
        public final double psi;
        public final double totalVariation;
        public final double maxBinShift;
        public final String severity;

        public ShiftReport(double psi, double totalVariation, double maxBinShift, String severity) {
            this.psi = psi;
            this.totalVariation = totalVariation;
            this.maxBinShift = maxBinShift;
            this.severity = severity;
        }
    }

    private PropensityShiftDetector() {}

    public static ShiftReport compare(double[] expected, double[] actual, int numBins) {
        int bins = Math.max(2, numBins);
        double[] p = histogram(expected, bins);
        double[] q = histogram(actual, bins);

        double psi = 0.0;
        double tv = 0.0;
        double maxShift = 0.0;
        for (int i = 0; i < bins; i++) {
            double pi = Math.max(1e-6, p[i]);
            double qi = Math.max(1e-6, q[i]);
            psi += (qi - pi) * Math.log(qi / pi);
            double diff = Math.abs(qi - pi);
            tv += diff;
            if (diff > maxShift) {
                maxShift = diff;
            }
        }
        tv *= 0.5;
        String sev = psi >= 0.25 ? "HIGH" : (psi >= 0.10 ? "MODERATE" : "LOW");
        return new ShiftReport(psi, tv, maxShift, sev);
    }

    private static double[] histogram(double[] values, int bins) {
        double[] counts = new double[bins];
        for (double v : values) {
            double c = Math.max(0.0, Math.min(1.0 - 1e-12, v));
            int idx = (int) Math.floor(c * bins);
            if (idx >= bins) idx = bins - 1;
            counts[idx] += 1.0;
        }
        double n = Math.max(1.0, values.length);
        for (int i = 0; i < bins; i++) {
            counts[i] /= n;
        }
        return counts;
    }
}
