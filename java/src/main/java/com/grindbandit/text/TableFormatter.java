package com.grindbandit.text;

import java.util.List;

/**
 * Renders aligned plain-text Markdown tables with column alignment controls
 * for CLI reports and automated diagnostics summaries.
 */
public final class TableFormatter {

    public enum Alignment {
        LEFT,
        RIGHT,
        CENTER
    }

    private TableFormatter() {}

    public static String renderMarkdown(
            List<String> headers, List<List<String>> rows, List<Alignment> alignments) {
        int cols = headers.size();
        StringBuilder sb = new StringBuilder();
        sb.append('|');
        for (int c = 0; c < cols; c++) {
            sb.append(' ').append(headers.get(c)).append(" |");
        }
        sb.append('\n');
        sb.append('|');
        for (int c = 0; c < cols; c++) {
            Alignment a = (alignments != null && c < alignments.size())
                    ? alignments.get(c) : Alignment.LEFT;
            String sep = switch (a) {
                case RIGHT -> "---:";
                case CENTER -> ":---:";
                case LEFT -> "---";
            };
            sb.append(' ').append(sep).append(" |");
        }
        sb.append('\n');
        for (List<String> row : rows) {
            sb.append('|');
            for (int c = 0; c < cols; c++) {
                String cell = c < row.size() ? row.get(c) : "";
                sb.append(' ').append(cell).append(" |");
            }
            sb.append('\n');
        }
        return sb.toString();
    }

    public static String renderAsciiBarChart(List<String> labels, double[] values, int width) {
        double max = 0.0;
        for (double v : values) {
            if (Math.abs(v) > max) max = Math.abs(v);
        }
        if (max == 0.0) max = 1.0;

        int maxLabelLen = 0;
        for (String l : labels) {
            if (l.length() > maxLabelLen) maxLabelLen = l.length();
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < labels.size() && i < values.length; i++) {
            int filled = (int) Math.round((Math.abs(values[i]) / max) * width);
            String bar = "#".repeat(Math.max(0, filled));
            sb.append(String.format("%-" + maxLabelLen + "s | %-" + width + "s %.4f\n",
                    labels.get(i), bar, values[i]));
        }
        return sb.toString();
    }
}
