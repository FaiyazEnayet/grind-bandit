package com.grindbandit.causal;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Nearest-neighbor Euclidean matching estimator for Average Treatment Effect
 * on the Treated (ATT) and ATE with Abadie-Imbens style control reuse.
 */
public final class MatchingEstimator {

    public record MatchResult(double att, double standardError, int matchedTreated, double meanMatchDistance) {
    }

    private MatchingEstimator() {
    }

    public static MatchResult estimateAtt(double[][] x, double[] treatment, double[] outcome, int kNeighbors) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireSameLength(treatment, outcome, "treatment", "outcome");
        MathGuards.requirePositiveInt(kNeighbors, "kNeighbors");
        List<Integer> treatedIdx = new ArrayList<>();
        List<Integer> controlIdx = new ArrayList<>();
        for (int i = 0; i < treatment.length; i++) {
            if (treatment[i] == 1.0) {
                treatedIdx.add(i);
            } else {
                controlIdx.add(i);
            }
        }
        if (treatedIdx.isEmpty() || controlIdx.isEmpty()) {
            throw new IllegalArgumentException("Both treated and control groups must be non-empty");
        }
        int effK = Math.min(kNeighbors, controlIdx.size());
        double[] diffs = new double[treatedIdx.size()];
        double totalDist = 0.0;

        for (int ti = 0; ti < treatedIdx.size(); ti++) {
            int tRow = treatedIdx.get(ti);
            double[] dists = new double[controlIdx.size()];
            Integer[] order = new Integer[controlIdx.size()];
            for (int ci = 0; ci < controlIdx.size(); ci++) {
                dists[ci] = VectorOps.distance2(x[tRow], x[controlIdx.get(ci)]);
                order[ci] = ci;
            }
            Arrays.sort(order, (a, b) -> Double.compare(dists[a], dists[b]));
            double y0Hat = 0.0;
            for (int m = 0; m < effK; m++) {
                int cPos = order[m];
                y0Hat += outcome[controlIdx.get(cPos)];
                totalDist += dists[cPos];
            }
            y0Hat /= effK;
            diffs[ti] = outcome[tRow] - y0Hat;
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(diffs);
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        return new MatchResult(stats.mean(), se, treatedIdx.size(), totalDist / (treatedIdx.size() * effK));
    }
}
