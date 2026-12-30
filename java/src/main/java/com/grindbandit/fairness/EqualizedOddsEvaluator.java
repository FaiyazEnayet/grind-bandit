package com.grindbandit.fairness;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Evaluates true positive rate (TPR) and false positive rate (FPR) disparities
 * across cohorts for binary reward predictors or eligibility classifiers.
 */
public final class EqualizedOddsEvaluator {

    public static final class GroupRates {
        public final double tpr;
        public final double fpr;
        public final int positives;
        public final int negatives;

        public GroupRates(double tpr, double fpr, int positives, int negatives) {
            this.tpr = tpr;
            this.fpr = fpr;
            this.positives = positives;
            this.negatives = negatives;
        }
    }

    public static final class Report {
        public final Map<String, GroupRates> byGroup;
        public final double tprGap;
        public final double fprGap;
        public final double equalizedOddsGap;

        public Report(Map<String, GroupRates> byGroup, double tprGap, double fprGap) {
            this.byGroup = byGroup;
            this.tprGap = tprGap;
            this.fprGap = fprGap;
            this.equalizedOddsGap = Math.max(tprGap, fprGap);
        }
    }

    private EqualizedOddsEvaluator() {}

    public static Report evaluate(String[] groups, int[] yTrue, int[] yPred) {
        int n = groups.length;
        if (yTrue.length != n || yPred.length != n || n == 0) {
            throw new IllegalArgumentException("Input arrays must match and be non-empty");
        }
        Map<String, int[]> counts = new LinkedHashMap<>(); // [tp, fn, fp, tn]
        for (int i = 0; i < n; i++) {
            int[] c = counts.computeIfAbsent(groups[i], k -> new int[4]);
            boolean t = yTrue[i] > 0;
            boolean p = yPred[i] > 0;
            if (t && p) c[0]++;
            else if (t) c[1]++;
            else if (p) c[2]++;
            else c[3]++;
        }
        Map<String, GroupRates> rates = new LinkedHashMap<>();
        double minTpr = 1.0, maxTpr = 0.0;
        double minFpr = 1.0, maxFpr = 0.0;
        for (Map.Entry<String, int[]> e : counts.entrySet()) {
            int[] c = e.getValue();
            int pos = c[0] + c[1];
            int neg = c[2] + c[3];
            double tpr = pos == 0 ? 0.0 : (double) c[0] / pos;
            double fpr = neg == 0 ? 0.0 : (double) c[2] / neg;
            rates.put(e.getKey(), new GroupRates(tpr, fpr, pos, neg));
            minTpr = Math.min(minTpr, tpr);
            maxTpr = Math.max(maxTpr, tpr);
            minFpr = Math.min(minFpr, fpr);
            maxFpr = Math.max(maxFpr, fpr);
        }
        return new Report(rates, maxTpr - minTpr, maxFpr - minFpr);
    }
}
