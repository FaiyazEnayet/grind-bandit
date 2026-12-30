package com.grindbandit.storage;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Renders structured diagnostic tables in Markdown, LaTeX, CSV, and aligned plain text.
 */
public final class MetricsTableBuilder {

    private final List<String> headers;
    private final List<List<String>> rows = new ArrayList<>();

    public MetricsTableBuilder(String... headers) {
        if (headers == null || headers.length == 0) {
            throw new IllegalArgumentException("headers must not be empty");
        }
        this.headers = Arrays.asList(headers.clone());
    }

    public MetricsTableBuilder addRow(String... cells) {
        MathGuards.requireNonNull(cells, "cells");
        if (cells.length != headers.size()) {
            throw new IllegalArgumentException("Expected " + headers.size() + " cells, got " + cells.length);
        }
        rows.add(Arrays.asList(cells.clone()));
        return this;
    }

    public String toMarkdown() {
        StringBuilder sb = new StringBuilder();
        sb.append("| ").append(String.join(" | ", headers)).append(" |\n");
        sb.append("|");
        for (int i = 0; i < headers.size(); i++) {
            sb.append(" --- |");
        }
        sb.append('\n');
        for (List<String> row : rows) {
            sb.append("| ").append(String.join(" | ", row)).append(" |\n");
        }
        return sb.toString();
    }

    public String toCsv() {
        StringBuilder sb = new StringBuilder();
        sb.append(joinCsv(headers)).append('\n');
        for (List<String> row : rows) {
            sb.append(joinCsv(row)).append('\n');
        }
        return sb.toString();
    }

    public String toLatex() {
        StringBuilder sb = new StringBuilder();
        sb.append("\\begin{tabular}{").append("l".repeat(headers.size())).append("}\n");
        sb.append("\\hline\n");
        sb.append(String.join(" & ", headers)).append(" \\\\\n\\hline\n");
        for (List<String> row : rows) {
            sb.append(String.join(" & ", row)).append(" \\\\\n");
        }
        sb.append("\\hline\n\\end{tabular}\n");
        return sb.toString();
    }

    public String toPlainText() {
        int[] widths = new int[headers.size()];
        for (int c = 0; c < headers.size(); c++) {
            widths[c] = headers.get(c).length();
        }
        for (List<String> row : rows) {
            for (int c = 0; c < row.size(); c++) {
                widths[c] = Math.max(widths[c], row.get(c).length());
            }
        }
        StringBuilder sb = new StringBuilder();
        appendAlignedRow(sb, headers, widths);
        for (int c = 0; c < widths.length; c++) {
            sb.append("-".repeat(widths[c]));
            if (c + 1 < widths.length) {
                sb.append("  ");
            }
        }
        sb.append('\n');
        for (List<String> row : rows) {
            appendAlignedRow(sb, row, widths);
        }
        return sb.toString();
    }

    public int rowCount() {
        return rows.size();
    }

    private static void appendAlignedRow(StringBuilder sb, List<String> row, int[] widths) {
        for (int c = 0; c < row.size(); c++) {
            String cell = row.get(c);
            sb.append(cell).append(" ".repeat(Math.max(0, widths[c] - cell.length())));
            if (c + 1 < row.size()) {
                sb.append("  ");
            }
        }
        sb.append('\n');
    }

    private static String joinCsv(List<String> cells) {
        List<String> escaped = new ArrayList<>(cells.size());
        for (String cell : cells) {
            if (cell.contains(",") || cell.contains("\"") || cell.contains("\n")) {
                escaped.add("\"" + cell.replace("\"", "\"\"") + "\"");
            } else {
                escaped.add(cell);
            }
        }
        return String.join(",", escaped);
    }
}
