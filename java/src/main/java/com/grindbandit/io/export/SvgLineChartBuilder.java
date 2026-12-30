package com.grindbandit.io.export;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Generates clean, self-contained SVG polyline charts for visualizing bandit
 * cumulative regret curves, rolling reward trends, and calibration diagnostics.
 */
public final class SvgLineChartBuilder {

    private static final String[] PALETTE = {"#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c"};

    private final String title;
    private final int width;
    private final int height;
    private final List<String> seriesNames = new ArrayList<>();
    private final List<double[]> seriesValues = new ArrayList<>();

    public SvgLineChartBuilder(String title, int width, int height) {
        this.title = title;
        this.width = Math.max(360, width);
        this.height = Math.max(220, height);
    }

    public SvgLineChartBuilder addSeries(String name, double[] values) {
        seriesNames.add(name);
        seriesValues.add(values.clone());
        return this;
    }

    public String render() {
        double minY = Double.POSITIVE_INFINITY;
        double maxY = Double.NEGATIVE_INFINITY;
        int maxLen = 1;
        for (double[] arr : seriesValues) {
            maxLen = Math.max(maxLen, arr.length);
            for (double v : arr) {
                minY = Math.min(minY, v);
                maxY = Math.max(maxY, v);
            }
        }
        if (!Double.isFinite(minY)) {
            minY = 0.0;
            maxY = 1.0;
        }
        double spanY = Math.max(1e-9, maxY - minY);
        int padL = 52;
        int padR = 24;
        int padT = 44;
        int padB = 34;
        int plotW = width - padL - padR;
        int plotH = height - padT - padB;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.ROOT,
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" viewBox=\"0 0 %d %d\">",
                width, height, width, height));
        sb.append("<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>");
        sb.append(String.format(Locale.ROOT,
                "<text x=\"16\" y=\"26\" font-family=\"sans-serif\" font-size=\"15\" font-weight=\"600\" fill=\"#111827\">%s</text>",
                escapeXml(title)));
        sb.append(String.format(Locale.ROOT,
                "<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"#d1d5db\" stroke-width=\"1\"/>",
                padL, padT + plotH, padL + plotW, padT + plotH));
        sb.append(String.format(Locale.ROOT,
                "<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"#d1d5db\" stroke-width=\"1\"/>",
                padL, padT, padL, padT + plotH));

        for (int s = 0; s < seriesValues.size(); s++) {
            double[] arr = seriesValues.get(s);
            if (arr.length == 0) continue;
            String color = PALETTE[s % PALETTE.length];
            sb.append("<polyline fill=\"none\" stroke=\"").append(color).append("\" stroke-width=\"2\" points=\"");
            for (int i = 0; i < arr.length; i++) {
                double x = padL + (maxLen <= 1 ? 0.0 : ((double) i / (maxLen - 1)) * plotW);
                double y = padT + plotH - ((arr[i] - minY) / spanY) * plotH;
                sb.append(String.format(Locale.ROOT, "%.1f,%.1f ", x, y));
            }
            sb.append("\"/>");
            int legendX = padL + s * 110;
            sb.append(String.format(Locale.ROOT,
                    "<text x=\"%d\" y=\"%d\" font-family=\"sans-serif\" font-size=\"11\" fill=\"%s\">%s</text>",
                    legendX, height - 10, color, escapeXml(seriesNames.get(s))));
        }
        sb.append("</svg>");
        return sb.toString();
    }

    private static String escapeXml(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }
}
