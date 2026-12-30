package com.grindbandit.metrics;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import java.util.Arrays;

/**
 * Binary classification metrics including confusion matrix counts, accuracy,
 * precision, recall, F1, MCC, ROC-AUC, PR-AUC, Brier score, and log-loss.
 */
public final class ClassificationMetrics {

    public record ConfusionMatrix(int tp, int fp, int tn, int fn) {
        public double accuracy() {
            int total = tp + fp + tn + fn;
            return total == 0 ? 0.0 : (double) (tp + tn) / total;
        }

        public double precision() {
            return (tp + fp) == 0 ? 0.0 : (double) tp / (tp + fp);
        }

        public double recall() {
            return (tp + fn) == 0 ? 0.0 : (double) tp / (tp + fn);
        }

        public double specificity() {
            return (tn + fp) == 0 ? 0.0 : (double) tn / (tn + fp);
        }

        public double f1() {
            double p = precision();
            double r = recall();
            return (p + r) == 0.0 ? 0.0 : (2.0 * p * r) / (p + r);
        }

        public double balancedAccuracy() {
            return 0.5 * (recall() + specificity());
        }

        public double mcc() {
            double num = (double) tp * tn - (double) fp * fn;
            double den = Math.sqrt((double) (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
            return den <= 0.0 ? 0.0 : num / den;
        }
    }

    private ClassificationMetrics() {
    }

    public static ConfusionMatrix confusionMatrix(double[] probs, double[] labels, double threshold) {
        MathGuards.requireSameLength(probs, labels, "probs", "labels");
        MathGuards.requireProbability(threshold, "threshold");
        int tp = 0;
        int fp = 0;
        int tn = 0;
        int fn = 0;
        for (int i = 0; i < probs.length; i++) {
            boolean pred = MathGuards.requireProbability(probs[i], "probs[" + i + "]") >= threshold;
            boolean actual = MathGuards.requireBinaryOutcome(labels[i], "labels[" + i + "]") == 1.0;
            if (pred && actual) {
                tp++;
            } else if (pred) {
                fp++;
            } else if (actual) {
                fn++;
            } else {
                tn++;
            }
        }
        return new ConfusionMatrix(tp, fp, tn, fn);
    }

    public static double brierScore(double[] probs, double[] labels) {
        MathGuards.requireSameLength(probs, labels, "probs", "labels");
        double sum = 0.0;
        for (int i = 0; i < probs.length; i++) {
            double d = MathGuards.requireProbability(probs[i], "probs[" + i + "]")
                    - MathGuards.requireBinaryOutcome(labels[i], "labels[" + i + "]");
            sum += d * d;
        }
        return sum / probs.length;
    }

    public static double logLoss(double[] probs, double[] labels, double eps) {
        MathGuards.requireSameLength(probs, labels, "probs", "labels");
        double sum = 0.0;
        for (int i = 0; i < probs.length; i++) {
            sum += SpecialFunctions.binaryCrossEntropy(
                    MathGuards.requireProbability(probs[i], "probs[" + i + "]"),
                    MathGuards.requireBinaryOutcome(labels[i], "labels[" + i + "]"),
                    eps);
        }
        return sum / probs.length;
    }

    /**
     * Exact ROC-AUC via Mann-Whitney rank statistic with average-rank tie handling.
     */
    public static double rocAuc(double[] scores, double[] labels) {
        MathGuards.requireSameLength(scores, labels, "scores", "labels");
        int n = scores.length;
        int pos = 0;
        int neg = 0;
        for (double y : labels) {
            if (MathGuards.requireBinaryOutcome(y, "label") == 1.0) {
                pos++;
            } else {
                neg++;
            }
        }
        if (pos == 0 || neg == 0) {
            return Double.NaN;
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> Double.compare(scores[i], scores[j]));
        double posRankSum = 0.0;
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && scores[order[j + 1]] == scores[order[i]]) {
                j++;
            }
            double avgRank = 0.5 * (i + j) + 1.0;
            for (int k = i; k <= j; k++) {
                if (labels[order[k]] == 1.0) {
                    posRankSum += avgRank;
                }
            }
            i = j + 1;
        }
        return (posRankSum - pos * (pos + 1.0) * 0.5) / ((double) pos * neg);
    }

    /**
     * Average Precision (stepwise area under the Precision-Recall curve).
     */
    public static double averagePrecision(double[] scores, double[] labels) {
        MathGuards.requireSameLength(scores, labels, "scores", "labels");
        int n = scores.length;
        int totalPos = 0;
        for (double y : labels) {
            if (MathGuards.requireBinaryOutcome(y, "label") == 1.0) {
                totalPos++;
            }
        }
        if (totalPos == 0) {
            return Double.NaN;
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> Double.compare(scores[j], scores[i]));
        int tp = 0;
        double ap = 0.0;
        for (int k = 0; k < n; k++) {
            if (labels[order[k]] == 1.0) {
                tp++;
                ap += (double) tp / (k + 1);
            }
        }
        return ap / totalPos;
    }
}
