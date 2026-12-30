package com.grindbandit.features;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Validates feature vectors and logged context matrices against declarative
 * column bounds, finiteness rules, and optional non-null constraints.
 */
public final class SchemaValidator {

    public record ColumnRule(String name, double minValue, double maxValue, boolean allowZeroVariance) {
        public ColumnRule {
            MathGuards.requireNonBlank(name, "name");
            if (minValue > maxValue) {
                throw new IllegalArgumentException("minValue > maxValue for column " + name);
            }
        }
    }

    public record Violation(int row, int column, String columnName, String message) {
    }

    public record ValidationReport(boolean valid, int rowCount, int columnCount, List<Violation> violations) {
        public ValidationReport {
            violations = Collections.unmodifiableList(new ArrayList<>(violations));
        }
    }

    private final List<ColumnRule> rules;

    public SchemaValidator(List<ColumnRule> rules) {
        MathGuards.requireNonEmpty(rules, "rules");
        this.rules = Collections.unmodifiableList(new ArrayList<>(rules));
    }

    public ValidationReport validate(double[][] matrix) {
        MathGuards.requireNonNull(matrix, "matrix");
        List<Violation> violations = new ArrayList<>();
        int expectedCols = rules.size();
        for (int r = 0; r < matrix.length; r++) {
            double[] row = matrix[r];
            if (row == null) {
                violations.add(new Violation(r, -1, "*", "Row is null"));
                continue;
            }
            if (row.length != expectedCols) {
                violations.add(new Violation(r, -1, "*",
                        "Expected " + expectedCols + " columns, got " + row.length));
                continue;
            }
            for (int c = 0; c < expectedCols; c++) {
                ColumnRule rule = rules.get(c);
                double val = row[c];
                if (!Double.isFinite(val)) {
                    violations.add(new Violation(r, c, rule.name(), "Non-finite value: " + val));
                } else if (val < rule.minValue() || val > rule.maxValue()) {
                    violations.add(new Violation(r, c, rule.name(),
                            "Value " + val + " outside [" + rule.minValue() + ", " + rule.maxValue() + "]"));
                }
            }
        }
        if (matrix.length >= 2) {
            for (int c = 0; c < expectedCols; c++) {
                ColumnRule rule = rules.get(c);
                if (!rule.allowZeroVariance() && isConstantColumn(matrix, c)) {
                    violations.add(new Violation(-1, c, rule.name(), "Zero variance column"));
                }
            }
        }
        return new ValidationReport(violations.isEmpty(), matrix.length, expectedCols, violations);
    }

    public List<ColumnRule> rules() {
        return rules;
    }

    private static boolean isConstantColumn(double[][] matrix, int col) {
        Double first = null;
        for (double[] row : matrix) {
            if (row != null && col < row.length && Double.isFinite(row[col])) {
                if (first == null) {
                    first = row[col];
                } else if (Math.abs(row[col] - first) > 1e-12) {
                    return false;
                }
            }
        }
        return first != null;
    }
}
