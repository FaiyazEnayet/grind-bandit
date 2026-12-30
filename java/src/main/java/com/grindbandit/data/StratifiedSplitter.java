package com.grindbandit.data;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Deterministic stratified train/test and k-fold splitting preserving binary
 * or multi-class label proportions across folds.
 */
public final class StratifiedSplitter {

    public record Split(int[] trainIndices, int[] testIndices) {
    }

    private StratifiedSplitter() {
    }

    public static Split trainTestSplit(int[] labels, double testFraction, long seed) {
        MathGuards.requireNonNull(labels, "labels");
        MathGuards.requireOpenInterval(testFraction, 0.0, 1.0, "testFraction");
        Map<Integer, List<Integer>> strata = groupByLabel(labels);
        DeterministicRng rng = new DeterministicRng(seed);
        List<Integer> train = new ArrayList<>();
        List<Integer> test = new ArrayList<>();

        for (List<Integer> group : strata.values()) {
            shuffle(group, rng);
            int nTest = Math.max(1, (int) Math.round(group.size() * testFraction));
            if (nTest >= group.size() && group.size() > 1) {
                nTest = group.size() - 1;
            }
            for (int i = 0; i < group.size(); i++) {
                if (i < nTest) {
                    test.add(group.get(i));
                } else {
                    train.add(group.get(i));
                }
            }
        }
        return new Split(toIntArray(train), toIntArray(test));
    }

    public static List<Split> kFold(int[] labels, int numFolds, long seed) {
        MathGuards.requireNonNull(labels, "labels");
        MathGuards.requireAtLeast(numFolds, 2, "numFolds");
        Map<Integer, List<Integer>> strata = groupByLabel(labels);
        DeterministicRng rng = new DeterministicRng(seed);
        int[] foldOf = new int[labels.length];
        for (List<Integer> group : strata.values()) {
            shuffle(group, rng);
            for (int i = 0; i < group.size(); i++) {
                foldOf[group.get(i)] = i % numFolds;
            }
        }
        List<Split> splits = new ArrayList<>(numFolds);
        for (int f = 0; f < numFolds; f++) {
            List<Integer> tr = new ArrayList<>();
            List<Integer> te = new ArrayList<>();
            for (int i = 0; i < labels.length; i++) {
                if (foldOf[i] == f) {
                    te.add(i);
                } else {
                    tr.add(i);
                }
            }
            splits.add(new Split(toIntArray(tr), toIntArray(te)));
        }
        return splits;
    }

    private static Map<Integer, List<Integer>> groupByLabel(int[] labels) {
        Map<Integer, List<Integer>> map = new LinkedHashMap<>();
        for (int i = 0; i < labels.length; i++) {
            map.computeIfAbsent(labels[i], k -> new ArrayList<>()).add(i);
        }
        return map;
    }

    private static void shuffle(List<Integer> list, DeterministicRng rng) {
        for (int i = list.size() - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            Integer tmp = list.get(i);
            list.set(i, list.get(j));
            list.set(j, tmp);
        }
    }

    private static int[] toIntArray(List<Integer> list) {
        int[] out = new int[list.size()];
        for (int i = 0; i < list.size(); i++) {
            out[i] = list.get(i);
        }
        return out;
    }
}
