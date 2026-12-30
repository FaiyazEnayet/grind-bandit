package com.grindbandit.io;

import com.grindbandit.calibration.CalibrationSummary;
import com.grindbandit.calibration.ReliabilityBin;
import com.grindbandit.sim.SimulationRunner;
import java.util.List;
import java.util.Locale;

/**
 * Generates clean, self-contained SVG diagnostic charts for reliability
 * diagrams and cumulative regret curves with zero external rendering libraries.
 */
public final class SvgChartGenerator {

    private SvgChartGenerator() {
    }

    public static String reliabilityDiagramSvg(CalibrationSummary summary, int width, int height) {
        int pad = 54;
        int plotW = width - 2 * pad;
        int plotH = height - 2 * pad;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US,
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" viewBox=\"0 0 %d %d\">\n",
                width, height, width, height));
        sb.append("<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n");
        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"28\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"15\" font-weight=\"bold\" fill=\"#1f2937\">Reliability Diagram (ECE=%.4f, Brier=%.4f)</text>\n",
                width / 2, summary.ece(), summary.brierScore()));

        // Plot border and grid
        sb.append(String.format(Locale.US,
                "<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"#f9fafb\" stroke=\"#d1d5db\"/>\n",
                pad, pad, plotW, plotH));
        for (int i = 0; i <= 5; i++) {
            double frac = i * 0.2;
            double x = pad + frac * plotW;
            double y = pad + plotH - frac * plotH;
            sb.append(String.format(Locale.US,
                    "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#e5e7eb\" stroke-dasharray=\"3,3\"/>\n",
                    pad, y, pad + plotW, y));
            sb.append(String.format(Locale.US,
                    "<text x=\"%d\" y=\"%.1f\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#4b5563\">%.1f</text>\n",
                    pad - 8, y + 4, frac));
            sb.append(String.format(Locale.US,
                    "<text x=\"%.1f\" y=\"%d\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#4b5563\">%.1f</text>\n",
                    x, pad + plotH + 18, frac));
        }

        // Perfect calibration diagonal
        sb.append(String.format(Locale.US,
                "<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"#6b7280\" stroke-width=\"1.5\" stroke-dasharray=\"6,4\"/>\n",
                pad, pad + plotH, pad + plotW, pad));

        // Bars
        for (ReliabilityBin b : summary.bins()) {
            double x0 = pad + b.lower() * plotW + 2.0;
            double bw = Math.max(4.0, (b.upper() - b.lower()) * plotW - 4.0);
            double bh = b.meanObserved() * plotH;
            double y0 = pad + plotH - bh;
            sb.append(String.format(Locale.US,
                    "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"#2563eb\" fill-opacity=\"0.75\" rx=\"2\"/>\n",
                    x0, y0, bw, bh));
        }

        // Axis labels
        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"%d\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#374151\">Mean Predicted Probability</text>\n",
                width / 2, height - 12));
        sb.append(String.format(Locale.US,
                "<text transform=\"translate(18,%d) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#374151\">Observed Frequency</text>\n",
                height / 2));
        sb.append("</svg>\n");
        return sb.toString();
    }

    public static String regretCurveSvg(
            List<SimulationRunner.StepTrace> trace, String policyName, int width, int height) {
        int pad = 54;
        int plotW = width - 2 * pad;
        int plotH = height - 2 * pad;
        double maxStep = Math.max(1, trace.isEmpty() ? 1 : trace.size() - 1);
        double maxRegret = 1e-6;
        for (SimulationRunner.StepTrace t : trace) {
            if (t.cumulativeRegret() > maxRegret) {
                maxRegret = t.cumulativeRegret();
            }
        }

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US,
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" viewBox=\"0 0 %d %d\">\n",
                width, height, width, height));
        sb.append("<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n");
        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"28\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"15\" font-weight=\"bold\" fill=\"#1f2937\">Cumulative Regret: %s</text>\n",
                width / 2, escapeXml(policyName)));
        sb.append(String.format(Locale.US,
                "<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"#f9fafb\" stroke=\"#d1d5db\"/>\n",
                pad, pad, plotW, plotH));

        if (!trace.isEmpty()) {
            StringBuilder pts = new StringBuilder();
            for (int i = 0; i < trace.size(); i++) {
                SimulationRunner.StepTrace t = trace.get(i);
                double x = pad + (i / maxStep) * plotW;
                double y = pad + plotH - (t.cumulativeRegret() / maxRegret) * plotH;
                if (i > 0) {
                    pts.append(' ');
                }
                pts.append(String.format(Locale.US, "%.1f,%.1f", x, y));
            }
            sb.append("<polyline fill=\"none\" stroke=\"#dc2626\" stroke-width=\"2\" points=\"")
                    .append(pts).append("\"/>\n");
        }

        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"%d\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#374151\">Step</text>\n",
                width / 2, height - 12));
        sb.append(String.format(Locale.US,
                "<text transform=\"translate(18,%d) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#374151\">Cumulative Regret</text>\n",
                height / 2));
        sb.append("</svg>\n");
        return sb.toString();
    }

    private static String escapeXml(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }
}
