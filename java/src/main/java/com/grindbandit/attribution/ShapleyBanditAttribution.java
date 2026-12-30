package com.grindbandit.attribution;

import java.util.Map;
import java.util.function.ToDoubleFunction;

/**
 * Exact cooperative Shapley value attribution over small sets of bandit features
 * or touchpoints (up to n <= 16) via bitmask coalition enumeration.
 */
public final class ShapleyBanditAttribution {

    private ShapleyBanditAttribution() {}

    public static double[] compute(int n, ToDoubleFunction<Integer> coalitionValue) {
        if (n < 1 || n > 16) {
            throw new IllegalArgumentException("Exact Shapley supports 1 <= n <= 16");
        }
        double[] fact = new double[n + 1];
        fact[0] = 1.0;
        for (int i = 1; i <= n; i++) fact[i] = fact[i - 1] * i;

        int totalMasks = 1 << n;
        double[] values = new double[totalMasks];
        for (int mask = 0; mask < totalMasks; mask++) {
            values[mask] = coalitionValue.applyAsDouble(mask);
        }

        double[] shap = new double[n];
        for (int i = 0; i < n; i++) {
            int bit = 1 << i;
            double sum = 0.0;
            for (int mask = 0; mask < totalMasks; mask++) {
                if ((mask & bit) != 0) continue;
                int s = Integer.bitCount(mask);
                double weight = (fact[s] * fact[n - s - 1]) / fact[n];
                sum += weight * (values[mask | bit] - values[mask]);
            }
            shap[i] = sum;
        }
        return shap;
    }

    public static double efficiencyGap(double[] shapleyValues, double fullValue, double emptyValue) {
        double s = 0.0;
        for (double v : shapleyValues) s += v;
        return Math.abs(s - (fullValue - emptyValue));
    }

    public static String formatTop(String[] names, double[] shapleyValues, Map<String, Double> out) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < names.length; i++) {
            out.put(names[i], shapleyValues[i]);
            sb.append(names[i]).append('=').append(String.format(java.util.Locale.ROOT, "%.4f", shapleyValues[i]));
            if (i + 1 < names.length) sb.append(", ");
        }
        return sb.toString();
    }
}
