package com.grindbandit.io.pipeline;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * RFC 4180 compliant CSV parser supporting quoted fields, escaped quotes,
 * header mapping, and typed numeric column extraction.
 */
public final class CsvTableReader {

    public static final class Table {
        public final List<String> headers;
        public final List<List<String>> rows;
        private final Map<String, Integer> headerIndex;

        public Table(List<String> headers, List<List<String>> rows) {
            this.headers = Collections.unmodifiableList(headers);
            this.rows = Collections.unmodifiableList(rows);
            Map<String, Integer> idx = new LinkedHashMap<>();
            for (int i = 0; i < headers.size(); i++) {
                idx.put(headers.get(i), i);
            }
            this.headerIndex = Collections.unmodifiableMap(idx);
        }

        public int rowCount() {
            return rows.size();
        }

        public int columnCount() {
            return headers.size();
        }

        public boolean hasColumn(String name) {
            return headerIndex.containsKey(name);
        }

        public String get(int row, String column) {
            Integer idx = headerIndex.get(column);
            if (idx == null) {
                throw new IllegalArgumentException("Unknown column: " + column);
            }
            List<String> r = rows.get(row);
            return idx < r.size() ? r.get(idx) : "";
        }

        public double[] getDoubleColumn(String column) {
            Integer idx = headerIndex.get(column);
            if (idx == null) {
                throw new IllegalArgumentException("Unknown column: " + column);
            }
            double[] out = new double[rows.size()];
            for (int i = 0; i < rows.size(); i++) {
                String raw = idx < rows.get(i).size() ? rows.get(i).get(idx).trim() : "";
                out[i] = raw.isEmpty() ? Double.NaN : Double.parseDouble(raw);
            }
            return out;
        }

        public int[] getIntColumn(String column) {
            Integer idx = headerIndex.get(column);
            if (idx == null) {
                throw new IllegalArgumentException("Unknown column: " + column);
            }
            int[] out = new int[rows.size()];
            for (int i = 0; i < rows.size(); i++) {
                String raw = idx < rows.get(i).size() ? rows.get(i).get(idx).trim() : "0";
                out[i] = Integer.parseInt(raw);
            }
            return out;
        }

        public String[] getStringColumn(String column) {
            Integer idx = headerIndex.get(column);
            if (idx == null) {
                throw new IllegalArgumentException("Unknown column: " + column);
            }
            String[] out = new String[rows.size()];
            for (int i = 0; i < rows.size(); i++) {
                out[i] = idx < rows.get(i).size() ? rows.get(i).get(idx) : "";
            }
            return out;
        }
    }

    private CsvTableReader() {}

    public static Table parse(String csvContent) {
        return parse(csvContent, ',');
    }

    public static Table parse(String csvContent, char delimiter) {
        if (csvContent == null || csvContent.isEmpty()) {
            return new Table(Collections.emptyList(), Collections.emptyList());
        }
        List<List<String>> parsedRows = parseRows(csvContent, delimiter);
        if (parsedRows.isEmpty()) {
            return new Table(Collections.emptyList(), Collections.emptyList());
        }
        List<String> headers = parsedRows.get(0);
        List<List<String>> data = new ArrayList<>(Math.max(0, parsedRows.size() - 1));
        for (int i = 1; i < parsedRows.size(); i++) {
            data.add(Collections.unmodifiableList(parsedRows.get(i)));
        }
        return new Table(headers, data);
    }

    public static List<List<String>> parseRows(String content, char delimiter) {
        List<List<String>> rows = new ArrayList<>();
        List<String> currentRow = new ArrayList<>();
        StringBuilder field = new StringBuilder();
        boolean inQuotes = false;
        int len = content.length();

        for (int i = 0; i < len; i++) {
            char c = content.charAt(i);
            if (inQuotes) {
                if (c == '"') {
                    if (i + 1 < len && content.charAt(i + 1) == '"') {
                        field.append('"');
                        i++;
                    } else {
                        inQuotes = false;
                    }
                } else {
                    field.append(c);
                }
            } else {
                if (c == '"') {
                    inQuotes = true;
                } else if (c == delimiter) {
                    currentRow.add(field.toString());
                    field.setLength(0);
                } else if (c == '\r') {
                    if (i + 1 < len && content.charAt(i + 1) == '\n') {
                        i++;
                    }
                    currentRow.add(field.toString());
                    field.setLength(0);
                    if (!(currentRow.size() == 1 && currentRow.get(0).isEmpty())) {
                        rows.add(currentRow);
                    }
                    currentRow = new ArrayList<>();
                } else if (c == '\n') {
                    currentRow.add(field.toString());
                    field.setLength(0);
                    if (!(currentRow.size() == 1 && currentRow.get(0).isEmpty())) {
                        rows.add(currentRow);
                    }
                    currentRow = new ArrayList<>();
                } else {
                    field.append(c);
                }
            }
        }
        if (field.length() > 0 || !currentRow.isEmpty()) {
            currentRow.add(field.toString());
            if (!(currentRow.size() == 1 && currentRow.get(0).isEmpty())) {
                rows.add(currentRow);
            }
        }
        return rows;
    }

    public static String escapeField(String value, char delimiter) {
        if (value == null) {
            return "";
        }
        boolean needsQuote = value.indexOf(delimiter) >= 0
                || value.indexOf('"') >= 0
                || value.indexOf('\n') >= 0
                || value.indexOf('\r') >= 0;
        if (!needsQuote) {
            return value;
        }
        return "\"" + value.replace("\"", "\"\"") + "\"";
    }

    public static String formatTable(Table table, char delimiter) {
        StringBuilder sb = new StringBuilder();
        for (int c = 0; c < table.headers.size(); c++) {
            if (c > 0) sb.append(delimiter);
            sb.append(escapeField(table.headers.get(c), delimiter));
        }
        sb.append('\n');
        for (List<String> row : table.rows) {
            for (int c = 0; c < row.size(); c++) {
                if (c > 0) sb.append(delimiter);
                sb.append(escapeField(row.get(c), delimiter));
            }
            sb.append('\n');
        }
        return sb.toString();
    }
}
