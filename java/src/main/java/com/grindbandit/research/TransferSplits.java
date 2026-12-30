package com.grindbandit.research;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.StableHash;
import com.grindbandit.model.Problem;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Family-grouped transfer evaluation splits matching
 * {@code grindbandit.research.transfer_splits}, ensuring held-out problem
 * families never leak into the training split.
 */
public final class TransferSplits {

    public record Split(String name, List<Problem> train, List<Problem> test, Set<String> heldOutFamilies) {
        public Split {
            train = List.copyOf(train);
            test = List.copyOf(test);
            heldOutFamilies = Set.copyOf(heldOutFamilies);
        }
    }

    private TransferSplits() {
    }

    public static List<Split> leaveOneFamilyOut(List<Problem> bank) {
        MathGuards.requireNonEmpty(bank, "bank");
        Set<String> families = new TreeSet<>();
        for (Problem p : bank) {
            families.add(p.family());
        }
        List<Split> splits = new ArrayList<>(families.size());
        for (String heldOut : families) {
            List<Problem> train = new ArrayList<>();
            List<Problem> test = new ArrayList<>();
            for (Problem p : bank) {
                if (heldOut.equals(p.family())) {
                    test.add(p);
                } else {
                    train.add(p);
                }
            }
            splits.add(new Split("lofo:" + heldOut, train, test, Set.of(heldOut)));
        }
        return splits;
    }

    public static Split hashFamilyHoldout(List<Problem> bank, double trainFraction, String salt) {
        MathGuards.requireNonEmpty(bank, "bank");
        MathGuards.requireOpenInterval(trainFraction, 0.0, 1.0, "trainFraction");
        String prefix = salt == null ? "transfer-v1:" : salt + ":";
        List<Problem> train = new ArrayList<>();
        List<Problem> test = new ArrayList<>();
        Set<String> heldOut = new TreeSet<>();
        for (Problem p : bank) {
            if (StableHash.hashUnit(prefix + p.family()) < trainFraction) {
                train.add(p);
            } else {
                test.add(p);
                heldOut.add(p.family());
            }
        }
        return new Split("hash_family_holdout", train, test, heldOut);
    }

    public static Map<String, Integer> familyCounts(List<Problem> bank) {
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (Problem p : bank) {
            counts.merge(p.family(), 1, Integer::sum);
        }
        return counts;
    }

    public static boolean verifyZeroLeakage(Split split) {
        Set<String> trainFamilies = new TreeSet<>();
        for (Problem p : split.train()) {
            trainFamilies.add(p.family());
        }
        for (Problem p : split.test()) {
            if (trainFamilies.contains(p.family())) {
                return false;
            }
        }
        return true;
    }
}
