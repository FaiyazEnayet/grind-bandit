package com.grindbandit.replay;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Stratified deterministic sampler preserving arm or segment proportions
 * when downsampling large offline bandit replay datasets.
 */
public final class StratifiedReplaySampler {

    private StratifiedReplaySampler() {}

    public static <T> List<T> sample(
            List<T> items, int[] strataKeys, double fraction, long seed) {
        Random rng = new Random(seed);
        Map<Integer, List<T>> byStratum = new LinkedHashMap<>();
        for (int i = 0; i < items.size(); i++) {
            byStratum.computeIfAbsent(strataKeys[i], k -> new ArrayList<>()).add(items.get(i));
        }
        List<T> result = new ArrayList<>();
        for (List<T> bucket : byStratum.values()) {
            List<T> copy = new ArrayList<>(bucket);
            for (int i = copy.size() - 1; i > 0; i--) {
                int j = rng.nextInt(i + 1);
                T tmp = copy.get(i);
                copy.set(i, copy.get(j));
                copy.set(j, tmp);
            }
            int keep = Math.max(1, (int) Math.round(copy.size() * Math.max(0.0, Math.min(1.0, fraction))));
            if (copy.isEmpty()) continue;
            result.addAll(copy.subList(0, Math.min(keep, copy.size())));
        }
        return result;
    }
}
