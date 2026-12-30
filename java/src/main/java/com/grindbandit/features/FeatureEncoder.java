package com.grindbandit.features;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.StableHash;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

/**
 * Categorical feature encoding utilities: one-hot, target encoding with Laplace
 * smoothing, frequency encoding, and deterministic hashing trick.
 */
public final class FeatureEncoder {

    private FeatureEncoder() {
    }

    public static final class OneHotEncoder {
        private final List<String> vocabulary = new ArrayList<>();
        private final Map<String, Integer> indexMap = new LinkedHashMap<>();

        public OneHotEncoder fit(List<String> values) {
            MathGuards.requireNonEmpty(values, "values");
            TreeSet<String> sorted = new TreeSet<>();
            for (String v : values) {
                if (v != null && !v.isBlank()) {
                    sorted.add(v);
                }
            }
            vocabulary.clear();
            indexMap.clear();
            int idx = 0;
            for (String token : sorted) {
                vocabulary.add(token);
                indexMap.put(token, idx++);
            }
            return this;
        }

        public double[] transformValue(String value) {
            double[] vec = new double[vocabulary.size()];
            Integer idx = indexMap.get(value);
            if (idx != null) {
                vec[idx] = 1.0;
            }
            return vec;
        }

        public double[][] transform(List<String> values) {
            MathGuards.requireNonNull(values, "values");
            double[][] out = new double[values.size()][vocabulary.size()];
            for (int i = 0; i < values.size(); i++) {
                out[i] = transformValue(values.get(i));
            }
            return out;
        }

        public List<String> vocabulary() {
            return Collections.unmodifiableList(vocabulary);
        }
    }

    public static final class TargetEncoder {
        private final double smoothing;
        private double globalMean;
        private final Map<String, Double> encoded = new LinkedHashMap<>();

        public TargetEncoder(double smoothing) {
            this.smoothing = MathGuards.requireNonNegative(smoothing, "smoothing");
        }

        public TargetEncoder fit(List<String> categories, double[] targets) {
            MathGuards.requireNonEmpty(categories, "categories");
            MathGuards.requireNonEmpty(targets, "targets");
            if (categories.size() != targets.length) {
                throw new IllegalArgumentException("categories and targets must have same length");
            }
            double sumAll = 0.0;
            Map<String, Double> sumMap = new LinkedHashMap<>();
            Map<String, Integer> countMap = new LinkedHashMap<>();
            for (int i = 0; i < categories.size(); i++) {
                double y = MathGuards.requireFinite(targets[i], "targets[" + i + "]");
                sumAll += y;
                String key = categories.get(i) == null ? "__MISSING__" : categories.get(i);
                sumMap.merge(key, y, Double::sum);
                countMap.merge(key, 1, Integer::sum);
            }
            globalMean = sumAll / targets.length;
            encoded.clear();
            for (Map.Entry<String, Integer> entry : countMap.entrySet()) {
                String k = entry.getKey();
                int cnt = entry.getValue();
                double val = (sumMap.get(k) + smoothing * globalMean) / (cnt + smoothing);
                encoded.put(k, val);
            }
            return this;
        }

        public double transformValue(String category) {
            String key = category == null ? "__MISSING__" : category;
            return encoded.getOrDefault(key, globalMean);
        }

        public double[] transform(List<String> categories) {
            MathGuards.requireNonNull(categories, "categories");
            double[] out = new double[categories.size()];
            for (int i = 0; i < categories.size(); i++) {
                out[i] = transformValue(categories.get(i));
            }
            return out;
        }

        public double globalMean() {
            return globalMean;
        }
    }

    /**
     * Signed feature hashing into a fixed-width dense vector.
     */
    public static double[] hashEncode(List<String> tokens, int numBuckets) {
        MathGuards.requireNonNull(tokens, "tokens");
        MathGuards.requirePositiveInt(numBuckets, "numBuckets");
        double[] out = new double[numBuckets];
        for (String token : tokens) {
            if (token == null || token.isEmpty()) {
                continue;
            }
            String digest = StableHash.sha256Hex("hash:" + token);
            int bucket = (int) (Long.parseUnsignedLong(digest.substring(0, 8), 16) % numBuckets);
            double sign = (Long.parseUnsignedLong(digest.substring(8, 16), 16) & 1L) == 0L ? 1.0 : -1.0;
            out[bucket] += sign;
        }
        return out;
    }

    public static Map<String, Double> frequencyEncode(List<String> categories) {
        MathGuards.requireNonEmpty(categories, "categories");
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (String c : categories) {
            String key = c == null ? "__MISSING__" : c;
            counts.merge(key, 1, Integer::sum);
        }
        Map<String, Double> freqs = new LinkedHashMap<>();
        double n = categories.size();
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            freqs.put(e.getKey(), e.getValue() / n);
        }
        return freqs;
    }
}
