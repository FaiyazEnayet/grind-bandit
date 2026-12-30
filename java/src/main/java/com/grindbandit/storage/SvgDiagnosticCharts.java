package com.grindbandit.storage;

import com.grindbandit.calibration.ReliabilityBin;
import com.grindbandit.math.MathGuards;
import java.util.List;
import java.util.Locale;

/**
 * Generates clean, self-contained SVG diagnostic plots (reliability diagrams,
 * forest plots for OPE estimators, and multi-series regret curves).
 */
public final class SvgDiagnosticCharts {

    private SvgDiagnosticCharts() {
    }

    public static String reliabilityDiagram(List<ReliabilityBin> bins, String title, int width, int height) {
        MathGuards.requireNonEmpty(bins, "bins");
        int pad = 52;
        int plotW = Math.max(100, width - 2 * pad);
        int plotH = Math.max(100, height - 2 * pad);
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.ROOT,
                "<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' viewBox='0 0 %d %d'>%n",
                width, height, width, height));
        sb.append("<rect width='100%' height='100%' fill='#ffffff'/>\n");
        sb.append(String.format(Locale.ROOT,
                "<text x='%d' y='26' text-anchor='middle' font-family='sans-serif' font-size='14' font-weight='bold'>%s</text>%n",
                width / 2, escapeXml(title)));
        sb.append(String.format(Locale.ROOT,
                "<rect x='%d' y='%d' width='%d' height='%d' fill='none' stroke='#333' stroke-width='1'/>%n",
                pad, pad, plotW, plotH));
        // Perfect calibration diagonal
        sb.append(String.format(Locale.ROOT,
                "<line x1='%d' y1='%d' x2='%d' y2='%d' stroke='#999' stroke-dasharray='4,4' stroke-width='1.5'/>%n",
                pad, pad + plotH, pad + plotW, pad));

        StringBuilder poly = new StringBuilder();
        for (ReliabilityBin bin : bins) {
            if (bin.count() <= 0) {
                continue;
            }
            double cx = pad + bin.meanPredicted() * plotW;
            double cy = pad + (1.0 - bin.meanObserved()) * plotH;
            poly.append(String.format(Locale.ROOT, "%.1f,%.1f ", cx, cy));
            sb.append(String.format(Locale.ROOT,
                    "<circle cx='%.1f' cy='%.1f' r='4' fill='#2563eb'/>%n", cx, cy));
        }
        if (poly.length() > 0) {
            sb.append(String.format(Locale.ROOT,
                    "<polyline fill='none' stroke='#2563eb' stroke-width='2' points='%s'/>%n", poly.toString().trim()));
        }
        sb.append("</svg>\n");
        return sb.toString();
    }

    public static String forestPlot(
            String[] labels,
            double[] estimates,
            double[] ciLowers,
            double[] ciUppers,
            String title,
            int width) {
        int n = labels.length;
        int rowH = 32;
        int padTop = 48;
        int padLeft = 140;
        int padRight = 32;
        int height = padTop + n * rowH + 36;
        double minVal = Double.POSITIVE_INFINITY;
        double maxVal = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            minVal = Math.min(minVal, Math.min(estimates[i], ciLowers[i]));
            maxVal = Math.max(maxVal, Math.max(estimates[i], ciUppers[i]));
        }
        if (maxVal - minVal < 1e-9) {
            minVal -= 0.1;
            maxVal += 0.1;
        }
        double plotW = Math.max(120, width - padLeft - padRight);
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.ROOT,
                "<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' viewBox='0 0 %d %d'>%n",
                width, height, width, height));
        sb.append("<rect width='100%' height='100%' fill='#ffffff'/>\n");
        sb.append(String.format(Locale.ROOT,
                "<text x='%d' y='26' text-anchor='middle' font-family='sans-serif' font-size='14' font-weight='bold'>%s</text>%n",
                width / 2, escapeXml(title)));

        for (int i = 0; i < n; i++) {
            double y = padTop + i * rowH + 16;
            double xLo = padLeft + ((ciLowers[i] - minVal) / (maxVal - minVal)) * plotW;
            double xHi = padLeft + ((ciUppers[i] - minVal) / (maxVal - minVal)) * plotW;
            double xEst = padLeft + ((estimates[i] - minVal) / (maxVal - minVal)) * plotW;
            sb.append(String.format(Locale.ROOT,
                    "<text x='%d' y='%.1f' text-anchor='end' font-family='sans-serif' font-size='12'>%s</text>%n",
                    padLeft - 10, y + 4, escapeXml(labels[i])));
            sb.append(String.format(Locale.ROOT,
                    "<line x1='%.1f' y1='%.1f' x2='%.1f' y2='%.1f' stroke='#1f2937' stroke-width='2'/>%n",
                    xLo, y, xHi, y));
            sb.append(String.format(Locale.ROOT,
                    "<circle cx='%.1f' cy='%.1f' r='4.5' fill='#059669'/>%n", xEst, y));
        }
        sb.append("</svg>\n");
        return sb.toString();
    }

    private static String escapeXml(String s) {
        return s.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("'", "&apos;")
                .replace("\"", "&quot;");
    }
}
