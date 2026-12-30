package com.grindbandit.io;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.DoublePredicate;

/**
 * Lightweight immutable-schema columnar table for numeric and categorical
 * experiment datasets, supporting filtering, sorting, aggregation, and CSV export.
 */
public final class ColumnarTable {

    private final List<String> numericColumns;
    private final List<String> stringColumns;
    private final Map<String, double[]> numericData;
    private final Map<String, String[]> stringData;
    private final int rowCount;

    public ColumnarTable(
            Map<String, double[]> numericData,
            Map<String, String[]> stringData) {
        this.numericData = new LinkedHashMap<>();
        this.stringData = new LinkedHashMap<>();
        int count = -1;
        if (numericData != null) {
            for (Map.Entry<String, double[]> e : numericData.entrySet()) {
                double[] arr = e.getValue().clone();
                if (count < 0) {
                    count = arr.length;
                } else if (arr.length != count) {
                    throw new IllegalArgumentException("Row count mismatch in column " + e.getKey());
                }
                this.numericData.put(e.getKey(), arr);
            }
        }
        if (stringData != null) {
            for (Map.Entry<String, String[]> e : stringData.entrySet()) {
                String[] arr = e.getValue().clone();
                if (count < 0) {
                    count = arr.length;
                } else if (arr.length != count) {
                    throw new IllegalArgumentException("Row count mismatch in column " + e.getKey());
                }
                this.stringData.put(e.getKey(), arr);
            }
        }
        this.rowCount = Math.max(0, count);
        this.numericColumns = Collections.unmodifiableList(new ArrayList<>(this.numericData.keySet()));
        this.stringColumns = Collections.unmodifiableList(new ArrayList<>(this.stringData.keySet()));
    }

    public int rowCount() {
        return rowCount;
    }

    public List<String> numericColumns() {
        return numericColumns;
    }

    public List<String> stringColumns() {
        return stringColumns;
    }

    public double[] numericColumn(String name) {
        double[] col = numericData.get(name);
        if (col == null) {
            throw new IllegalArgumentException("Unknown numeric column: " + name);
        }
        return col.clone();
    }

    public String[] stringColumn(String name) {
        String[] col = stringData.get(name);
        if (col == null) {
            throw new IllegalArgumentException("Unknown string column: " + name);
        }
        return col.clone();
    }

    public ColumnarTable filterByNumeric(String column, DoublePredicate predicate) {
        double[] col = numericData.get(column);
        if (col == null) {
            throw new IllegalArgumentException("Unknown numeric column: " + column);
        }
        MathGuards.requireNonNull(predicate, "predicate");
        List<Integer> keep = new ArrayList<>();
        for (int i = 0; i < rowCount; i++) {
            if (predicate.test(col[i])) {
                keep.add(i);
            }
        }
        return sliceByIndices(keep);
    }

    public ColumnarTable filterByString(String column, String expectedValue) {
        String[] col = stringData.get(column);
        if (col == null) {
            throw new IllegalArgumentException("Unknown string column: " + column);
        }
        List<Integer> keep = new ArrayList<>();
        for (int i = 0; i < rowCount; i++) {
            if (expectedValue == null ? col[i] == null : expectedValue.equals(col[i])) {
                keep.add(i);
            }
        }
        return sliceByIndices(keep);
    }

    public ColumnarTable sortByNumeric(String column, boolean ascending) {
        double[] col = numericData.get(column);
        if (col == null) {
            throw new IllegalArgumentException("Unknown numeric column: " + column);
        }
        Integer[] order = new Integer[rowCount];
        for (int i = 0; i < rowCount; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> ascending
                ? Double.compare(col[i], col[j])
                : Double.compare(col[j], col[i]));
        return sliceByIndices(Arrays.asList(order));
    }

    public Map<String, ColumnarTable> groupBy(String stringColumn) {
        String[] col = stringData.get(stringColumn);
        if (col == null) {
            throw new IllegalArgumentException("Unknown string column: " + stringColumn);
        }
        Map<String, List<Integer>> groups = new LinkedHashMap<>();
        for (int i = 0; i < rowCount; i++) {
            String key = col[i] == null ? "__NULL__" : col[i];
            groups.computeIfAbsent(key, k -> new ArrayList<>()).add(i);
        }
        Map<String, ColumnarTable> result = new LinkedHashMap<>();
        for (Map.Entry<String, List<Integer>> e : groups.entrySet()) {
            result.put(e.getKey(), sliceByIndices(e.getValue()));
        }
        return result;
    }

    public Map<String, Double> summaryMeans() {
        Map<String, Double> means = new LinkedHashMap<>();
        for (Map.Entry<String, double[]> e : numericData.entrySet()) {
            means.put(e.getKey(), rowCount == 0 ? Double.NaN : DescriptiveStats.mean(e.getValue()));
        }
        return means;
    }

    public String toCsv() {
        StringBuilder sb = new StringBuilder();
        List<String> headers = new ArrayList<>();
        headers.addAll(stringColumns);
        headers.addAll(numericColumns);
        sb.append(String.join(",", headers)).append('\n');
        for (int r = 0; r < rowCount; r++) {
            List<String> cells = new ArrayList<>(headers.size());
            for (String sc : stringColumns) {
                String v = stringData.get(sc)[r];
                cells.add(CsvWriter.escape(v == null ? "" : v));
            }
            for (String nc : numericColumns) {
                cells.add(Double.toString(numericData.get(nc)[r]));
            }
            sb.append(String.join(",", cells)).append('\n');
        }
        return sb.toString();
    }

    private ColumnarTable sliceByIndices(List<Integer> indices) {
        int n = indices.size();
        Map<String, double[]> newNum = new LinkedHashMap<>();
        for (Map.Entry<String, double[]> e : numericData.entrySet()) {
            double[] src = e.getValue();
            double[] dst = new double[n];
            for (int i = 0; i < n; i++) {
                dst[i] = src[indices.get(i)];
            }
            newNum.put(e.getKey(), dst);
        }
        Map<String, String[]> newStr = new LinkedHashMap<>();
        for (Map.Entry<String, String[]> e : stringData.entrySet()) {
            String[] src = e.getValue();
            String[] dst = new String[n];
            for (int i = 0; i < n; i++) {
                dst[i] = src[indices.get(i)];
            }
            newStr.put(e.getKey(), dst);
        }
        return new ColumnarTable(newNum, newStr);
    }
}
