package com.grindbandit.scheduling;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Priority queue planner ordering overdue practice items by recall urgency,
 * mastery gap, and expected learning gain per unit time.
 */
public final class ReviewQueuePlanner {

    public static final class ReviewCandidate {
        public final String itemId;
        public final double recallProbability;
        public final double importanceWeight;
        public final double estimatedSeconds;
        public final boolean overdue;

        public ReviewCandidate(
                String itemId,
                double recallProbability,
                double importanceWeight,
                double estimatedSeconds,
                boolean overdue) {
            this.itemId = itemId;
            this.recallProbability = Math.max(0.0, Math.min(1.0, recallProbability));
            this.importanceWeight = Math.max(0.0, importanceWeight);
            this.estimatedSeconds = Math.max(1.0, estimatedSeconds);
            this.overdue = overdue;
        }

        public double priorityScore() {
            double gain = (1.0 - recallProbability) * importanceWeight;
            if (overdue) {
                gain *= 1.25;
            }
            return gain / estimatedSeconds;
        }
    }

    private ReviewQueuePlanner() {}

    public static List<ReviewCandidate> planSession(
            List<ReviewCandidate> candidates, double sessionBudgetSeconds, int maxItems) {
        List<ReviewCandidate> sorted = new ArrayList<>(candidates);
        sorted.sort(Comparator.comparingDouble(ReviewCandidate::priorityScore)
                .reversed()
                .thenComparing(c -> c.itemId));

        List<ReviewCandidate> selected = new ArrayList<>();
        double elapsed = 0.0;
        for (ReviewCandidate c : sorted) {
            if (selected.size() >= maxItems) {
                break;
            }
            if (elapsed + c.estimatedSeconds <= sessionBudgetSeconds || selected.isEmpty()) {
                selected.add(c);
                elapsed += c.estimatedSeconds;
            }
        }
        return selected;
    }

    public static double totalEstimatedSeconds(List<ReviewCandidate> plan) {
        double total = 0.0;
        for (ReviewCandidate c : plan) {
            total += c.estimatedSeconds;
        }
        return total;
    }
}
