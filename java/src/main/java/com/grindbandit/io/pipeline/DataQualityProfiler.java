package com.grindbandit.io.pipeline;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Profiles numeric and categorical columns for missingness, cardinality,
 * quantiles, skewness, and basic data quality anomalies.
 */
public final class DataQualityProfiler {

    public static final class NumericProfile {
        public final String columnName;
        public final int totalCount;
        public final int missingCount;
        public final double missingFraction;
        public final double min;
        public final double p25;
        public final double median;
        public final double p75;
        public final double max;
        public final double mean;
        public final double stdDev;
        public final int zeroCount;
        public final int negativeCount;

        public NumericProfile(
                String columnName,
                int totalCount,
                int missingCount,
                double min,
                double p25,
                double median,
                double p75,
                double max,
                double mean,
                double stdDev,
                int zeroCount,
                int negativeCount) {
            this.columnName = columnName;
            this.totalCount = totalCount;
            this.missingCount = missingCount;
            this.missingFraction = totalCount > 0 ? (double) missingCount / totalCount : 0.0;
            this.min = min;
            this.p25 = p25;
            this.median = median;
            this.p75 = p75;
            this.max = max;
            this.mean = mean;
            this.stdDev = stdDev;
            this.zeroCount = zeroCount;
            this.negativeCount = negativeCount;
        }

        public boolean isConstant() {
            return totalCount > missingCount && stdDev == 0.0;
        }
    }

    public static final class CategoricalProfile {
        public final String columnName;
        public final int totalCount;
        public final int missingCount;
        public final int uniqueCount;
        public final double cardinalityRatio;
        public final String topValue;
        public final int topCount;

        public CategoricalProfile(
                String columnName,
                int totalCount,
                int missingCount,
                int uniqueCount,
                String topValue,
                int topCount) {
            this.columnName = columnName;
            this.totalCount = totalCount;
            this.missingCount = missingCount;
            this.uniqueCount = uniqueCount;
            int valid = totalCount - missingCount;
            this.cardinalityRatio = valid > 0 ? (double) uniqueCount / valid : 0.0;
            this.topValue = topValue;
            this.topCount = topCount;
        }
    }

    private DataQualityProfiler() {}

    public static NumericProfile profileNumeric(String columnName, double[] values) {
        int n = values.length;
        int missing = 0;
        int zeros = 0;
        int negatives = 0;
        double[] valid = new double[n];
        int validCount = 0;

        for (double v : values) {
            if (!Double.isFinite(v)) {
                missing++;
            } else {
                valid[validCount++] = v;
                if (v == 0.0) zeros++;
                if (v < 0.0) negatives++;
            }
        }
        if (validCount == 0) {
            return new NumericProfile(columnName, n, missing,
                    Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN,
                    Double.NaN, Double.NaN, 0, 0);
        }

        double[] sorted = Arrays.copyOf(valid, validCount);
        Arrays.sort(sorted);

        double sum = 0.0;
        for (double v : sorted) sum += v;
        double mean = sum / validCount;

        double varSum = 0.0;
        for (double v : sorted) {
            double d = v - mean;
            varSum += d * d;
        }
        double std = validCount > 1 ? Math.sqrt(varSum / (validCount - 1)) : 0.0;

        return new NumericProfile(
                columnName,
                n,
                missing,
                sorted[0],
                quantile(sorted, 0.25),
                quantile(sorted, 0.50),
                quantile(sorted, 0.75),
                sorted[validCount - 1],
                mean,
                std,
                zeros,
                negatives);
    }

    public static CategoricalProfile profileCategorical(String columnName, String[] values) {
        int n = values.length;
        int missing = 0;
        java.util.Map<String, Integer> counts = new java.util.LinkedHashMap<>();

        for (String v : values) {
            if (v == null || v.isBlank()) {
                missing++;
            } else {
                counts.merge(v, 1, Integer::sum);
            }
        }

        String topVal = "";
        int topCnt = 0;
        for (java.util.Map.Entry<String, Integer> e : counts.entrySet()) {
            if (e.getValue() > topCnt) {
                topCnt = e.getValue();
                topVal = e.getKey();
            }
        }
        return new CategoricalProfile(columnName, n, missing, counts.size(), topVal, topCnt);
    }

    public static List<String> detectIssues(NumericProfile p, double maxMissingRate) {
        List<String> issues = new ArrayList<>();
        if (p.missingFraction > maxMissingRate) {
            issues.add(String.format("%s: missing rate %.2f%% exceeds threshold %.2f%%",
                    p.columnName, p.missingFraction * 100.0, maxMissingRate * 100.0));
        }
        if (p.isConstant()) {
            issues.add(p.columnName + ": constant value detected");
        }
        if (p.totalCount == p.missingCount) {
            issues.add(p.columnName + ": all values missing");
        }
        return Collections.unmodifiableList(issues);
    }

    public static int countDuplicateRows(CsvTableReader.Table table) {
        Set<String> seen = new HashSet<>();
        int dupes = 0;
        for (List<String> row : table.rows) {
            String key = String.join("\u001f", row);
            if (!seen.add(key)) {
                dupes++;
            }
        }
        return dupes;
    }

    private static double quantile(double[] sorted, double q) {
        if (sorted.length == 1) return sorted[0];
        double pos = q * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        double frac = pos - lo;
        return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    }
}
