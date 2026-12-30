package com.grindbandit.reporting;

/**
 * Zero-dependency SVG chart generators for standalone diagnostic HTML reports:
 * line plots, horizontal bar charts, and calibration reliability diagrams.
 */
public final class SvgCharts {

    private SvgCharts() {}

    public static String lineChart(
            String title, double[] values, int width, int height, String strokeColor) {
        int pad = 36;
        int plotW = Math.max(10, width - 2 * pad);
        int plotH = Math.max(10, height - 2 * pad);
        double min = Double.POSITIVE_INFINITY, max = Double.NEGATIVE_INFINITY;
        for (double v : values) {
            if (v < min) min = v;
            if (v > max) max = v;
        }
        if (!Double.isFinite(min) || Math.abs(max - min) < 1e-12) {
            min = 0.0;
            max = Math.max(1.0, max);
        }
        StringBuilder pts = new StringBuilder();
        for (int i = 0; i < values.length; i++) {
            double x = pad + (values.length > 1 ? (double) i / (values.length - 1) : 0.5) * plotW;
            double y = pad + (1.0 - (values[i] - min) / (max - min)) * plotH;
            if (i > 0) pts.append(' ');
            pts.append(String.format("%.1f,%.1f", x, y));
        }
        return String.format(
                "<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' viewBox='0 0 %d %d'>"
                + "<rect width='100%%' height='100%%' fill='#ffffff'/>"
                + "<text x='%d' y='20' font-family='sans-serif' font-size='13' fill='#111827'>%s</text>"
                + "<rect x='%d' y='%d' width='%d' height='%d' fill='none' stroke='#e5e7eb'/>"
                + "<polyline fill='none' stroke='%s' stroke-width='2' points='%s'/>"
                + "</svg>",
                width, height, width, height, pad, escape(title), pad, pad, plotW, plotH, strokeColor, pts);
    }

    public static String barChart(
            String title, String[] labels, double[] values, int width, int height, String fillColor) {
        int pad = 40;
        int plotW = Math.max(10, width - 2 * pad);
        int plotH = Math.max(10, height - 2 * pad);
        double max = 0.0;
        for (double v : values) if (v > max) max = v;
        if (max <= 1e-12) max = 1.0;

        StringBuilder bars = new StringBuilder();
        int n = Math.min(labels.length, values.length);
        double slot = plotW / Math.max(1.0, n);
        double barW = slot * 0.68;
        for (int i = 0; i < n; i++) {
            double h = (values[i] / max) * plotH;
            double x = pad + i * slot + (slot - barW) * 0.5;
            double y = pad + plotH - h;
            bars.append(String.format(
                    "<rect x='%.1f' y='%.1f' width='%.1f' height='%.1f' fill='%s' rx='2'/>"
                    + "<text x='%.1f' y='%d' text-anchor='middle' font-family='sans-serif' font-size='10' fill='#4b5563'>%s</text>",
                    x, y, barW, h, fillColor, x + barW * 0.5, pad + plotH + 14, escape(labels[i])));
        }
        return String.format(
                "<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' viewBox='0 0 %d %d'>"
                + "<rect width='100%%' height='100%%' fill='#ffffff'/>"
                + "<text x='%d' y='20' font-family='sans-serif' font-size='13' fill='#111827'>%s</text>"
                + "%s</svg>",
                width, height, width, height, pad, escape(title), bars);
    }

    public static String reliabilityDiagram(
            String title, double[] binConf, double[] binAcc, int size) {
        int pad = 36;
        int plot = Math.max(20, size - 2 * pad);
        StringBuilder dots = new StringBuilder();
        for (int i = 0; i < Math.min(binConf.length, binAcc.length); i++) {
            double x = pad + Math.max(0.0, Math.min(1.0, binConf[i])) * plot;
            double y = pad + (1.0 - Math.max(0.0, Math.min(1.0, binAcc[i]))) * plot;
            dots.append(String.format("<circle cx='%.1f' cy='%.1f' r='4' fill='#2563eb'/>", x, y));
        }
        return String.format(
                "<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' viewBox='0 0 %d %d'>"
                + "<rect width='100%%' height='100%%' fill='#ffffff'/>"
                + "<text x='%d' y='20' font-family='sans-serif' font-size='13' fill='#111827'>%s</text>"
                + "<line x1='%d' y1='%d' x2='%d' y2='%d' stroke='#9ca3af' stroke-dasharray='4,4'/>"
                + "%s</svg>",
                size, size, size, size, pad, escape(title),
                pad, pad + plot, pad + plot, pad, dots);
    }

    private static String escape(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }
}
