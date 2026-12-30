package com.grindbandit.text;

/**
 * Renders lightweight ASCII sparklines, histograms, and line plots for
 * terminal diagnostics output without external charting dependencies.
 */
public final class AsciiChartRenderer {

    private static final char[] SPARK_CHARS = {'_', '.', '-', '~', '=', '+', '*', '#'};

    private AsciiChartRenderer() {}

    public static String sparkline(double[] values) {
        if (values == null || values.length == 0) {
            return "";
        }
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (double v : values) {
            if (v < min) min = v;
            if (v > max) max = v;
        }
        double span = max - min;
        StringBuilder sb = new StringBuilder(values.length);
        for (double v : values) {
            int idx = span <= 1e-12
                    ? SPARK_CHARS.length / 2
                    : (int) Math.round(((v - min) / span) * (SPARK_CHARS.length - 1));
            idx = Math.max(0, Math.min(SPARK_CHARS.length - 1, idx));
            sb.append(SPARK_CHARS[idx]);
        }
        return sb.toString();
    }

    public static String histogram(double[] values, int bins, int maxBarWidth) {
        if (values == null || values.length == 0) {
            return "";
        }
        int numBins = Math.max(1, bins);
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (double v : values) {
            if (v < min) min = v;
            if (v > max) max = v;
        }
        double span = Math.max(1e-12, max - min);
        int[] counts = new int[numBins];
        int maxCount = 0;
        for (double v : values) {
            int b = (int) Math.floor(((v - min) / span) * numBins);
            if (b >= numBins) b = numBins - 1;
            if (b < 0) b = 0;
            counts[b]++;
            if (counts[b] > maxCount) maxCount = counts[b];
        }

        StringBuilder sb = new StringBuilder();
        double width = span / numBins;
        for (int b = 0; b < numBins; b++) {
            double lo = min + b * width;
            double hi = lo + width;
            int barLen = maxCount > 0 ? (int) Math.round(((double) counts[b] / maxCount) * maxBarWidth) : 0;
            sb.append(String.format("[%7.3f, %7.3f) | %s (%d)\n",
                    lo, hi, "#".repeat(Math.max(0, barLen)), counts[b]));
        }
        return sb.toString();
    }
}
