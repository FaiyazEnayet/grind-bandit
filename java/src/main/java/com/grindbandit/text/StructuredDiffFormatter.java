package com.grindbandit.text;

import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Formats side-by-side numeric and string configuration diffs for CLI inspection.
 */
public final class StructuredDiffFormatter {

    private StructuredDiffFormatter() {}

    public static String diffMaps(Map<String, String> before, Map<String, String> after) {
        Set<String> keys = new TreeSet<>();
        keys.addAll(before.keySet());
        keys.addAll(after.keySet());

        StringBuilder sb = new StringBuilder();
        for (String key : keys) {
            String b = before.get(key);
            String a = after.get(key);
            if (b == null) {
                sb.append("+ ").append(key).append(" = ").append(a).append('\n');
            } else if (a == null) {
                sb.append("- ").append(key).append(" = ").append(b).append('\n');
            } else if (!b.equals(a)) {
                sb.append("~ ").append(key).append(": ").append(b).append(" -> ").append(a).append('\n');
            }
        }
        return sb.toString();
    }

    public static String diffNumericMaps(
            Map<String, Double> before, Map<String, Double> after, double tolerance) {
        Set<String> keys = new TreeSet<>();
        keys.addAll(before.keySet());
        keys.addAll(after.keySet());

        StringBuilder sb = new StringBuilder();
        for (String key : keys) {
            Double b = before.get(key);
            Double a = after.get(key);
            if (b == null) {
                sb.append(String.format("+ %s = %.6f\n", key, a));
            } else if (a == null) {
                sb.append(String.format("- %s = %.6f\n", key, b));
            } else if (Math.abs(a - b) > tolerance) {
                sb.append(String.format("~ %s: %.6f -> %.6f (%+.6f)\n", key, b, a, a - b));
            }
        }
        return sb.toString();
    }
}
