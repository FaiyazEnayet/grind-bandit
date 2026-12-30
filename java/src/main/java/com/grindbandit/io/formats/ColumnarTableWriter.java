package com.grindbandit.io.formats;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * In-memory columnar table builder that renders deterministic CSV, TSV, and
 * Markdown outputs with fixed numeric formatting.
 */
public final class ColumnarTableWriter {

    private final List<String> columns = new ArrayList<>();
    private final Map<String, List<String>> data = new LinkedHashMap<>();

    public ColumnarTableWriter addColumn(String name, double[] values, int decimals) {
        columns.add(name);
        List<String> col = new ArrayList<>(values.length);
        String fmt = "%." + Math.max(0, decimals) + "f";
        for (double v : values) col.add(String.format(java.util.Locale.ROOT, fmt, v));
        data.put(name, col);
        return this;
    }

    public ColumnarTableWriter addStringColumn(String name, List<String> values) {
        columns.add(name);
        data.put(name, new ArrayList<>(values));
        return this;
    }

    public int rowCount() {
        return columns.isEmpty() ? 0 : data.get(columns.get(0)).size();
    }

    public String toDelimited(char delimiter) {
        StringBuilder sb = new StringBuilder();
        sb.append(String.join(String.valueOf(delimiter), columns)).append('\n');
        int rows = rowCount();
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns.size(); c++) {
                if (c > 0) sb.append(delimiter);
                sb.append(escape(data.get(columns.get(c)).get(r), delimiter));
            }
            sb.append('\n');
        }
        return sb.toString();
    }

    public String toMarkdown() {
        StringBuilder sb = new StringBuilder();
        sb.append("| ").append(String.join(" | ", columns)).append(" |\n");
        sb.append('|');
        for (int c = 0; c < columns.size(); c++) sb.append(" --- |");
        sb.append('\n');
        int rows = rowCount();
        for (int r = 0; r < rows; r++) {
            sb.append("| ");
            for (int c = 0; c < columns.size(); c++) {
                if (c > 0) sb.append(" | ");
                sb.append(data.get(columns.get(c)).get(r));
            }
            sb.append(" |\n");
        }
        return sb.toString();
    }

    private static String escape(String s, char delim) {
        if (s.indexOf(delim) >= 0 || s.indexOf('"') >= 0 || s.indexOf('\n') >= 0) {
            return "\"" + s.replace("\"", "\"\"") + "\"";
        }
        return s;
    }
}
