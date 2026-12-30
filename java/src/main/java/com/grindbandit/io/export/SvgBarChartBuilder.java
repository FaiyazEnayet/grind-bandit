package com.grindbandit.io.export;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Generates clean, self-contained SVG horizontal and vertical bar charts for
 * comparing bandit policy rewards, ESS, or calibration errors without dependencies.
 */
public final class SvgBarChartBuilder {

    private final String title;
    private final int width;
    private final int height;
    private final List<String> labels = new ArrayList<>();
    private final List<Double> values = new ArrayList<>();
    private String accentColor = "#2563eb";

    public SvgBarChartBuilder(String title, int width, int height) {
        this.title = title;
        this.width = Math.max(320, width);
        this.height = Math.max(200, height);
    }

    public SvgBarChartBuilder addBar(String label, double value) {
        labels.add(label);
        values.add(value);
        return this;
    }

    public SvgBarChartBuilder color(String hexColor) {
        this.accentColor = hexColor;
        return this;
    }

    public String render() {
        double maxVal = 1e-9;
        for (double v : values) {
            if (Math.abs(v) > maxVal) maxVal = Math.abs(v);
        }
        int padLeft = 110;
        int padRight = 60;
        int padTop = 44;
        int padBottom = 24;
        int plotW = width - padLeft - padRight;
        int plotH = height - padTop - padBottom;
        int n = Math.max(1, labels.size());
        double rowH = (double) plotH / n;
        double barH = Math.max(8.0, rowH * 0.62);

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.ROOT,
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" viewBox=\"0 0 %d %d\">",
                width, height, width, height));
        sb.append("<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>");
        sb.append(String.format(Locale.ROOT,
                "<text x=\"16\" y=\"26\" font-family=\"sans-serif\" font-size=\"15\" font-weight=\"600\" fill=\"#111827\">%s</text>",
                escapeXml(title)));

        for (int i = 0; i < labels.size(); i++) {
            double v = Math.max(0.0, values.get(i));
            double bw = (v / maxVal) * plotW;
            double y = padTop + i * rowH + (rowH - barH) * 0.5;
            double textY = y + barH * 0.68;
            sb.append(String.format(Locale.ROOT,
                    "<text x=\"%d\" y=\"%.1f\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#374151\">%s</text>",
                    padLeft - 8, textY, escapeXml(labels.get(i))));
            sb.append(String.format(Locale.ROOT,
                    "<rect x=\"%d\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" rx=\"3\" fill=\"%s\"/>",
                    padLeft, y, bw, barH, accentColor));
            sb.append(String.format(Locale.ROOT,
                    "<text x=\"%.1f\" y=\"%.1f\" font-family=\"monospace\" font-size=\"11\" fill=\"#111827\">%.4f</text>",
                    padLeft + bw + 6, textY, values.get(i)));
        }
        sb.append("</svg>");
        return sb.toString();
    }

    private static String escapeXml(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }
}
