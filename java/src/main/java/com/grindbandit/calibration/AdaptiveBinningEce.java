package com.grindbandit.calibration;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Equal-mass (adaptive quantile) Expected Calibration Error and Brier score
 * decomposition (reliability - resolution + uncertainty).
 */
public final class AdaptiveBinningEce {

    public record BrierDecomposition(
            double brierScore,
            double reliability,
            double resolution,
            double uncertainty,
            double baseRate,
            int numBins) {
    }

    public record AdaptiveSummary(
            double adaptiveEce,
            double adaptiveMce,
            double rmsce,
            int sampleCount,
            List<ReliabilityBin> bins) {
    }

    private AdaptiveBinningEce() {
    }

    public static AdaptiveSummary evaluate(double[] probs, double[] outcomes, int numBins) {
        MathGuards.requireSameLength(probs, outcomes, "probs", "outcomes");
        MathGuards.requireAtLeast(numBins, 1, "numBins");
        int n = probs.length;
        if (n == 0) {
            throw new IllegalArgumentException("probs must not be empty");
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            MathGuards.requireProbability(probs[i], "probs[" + i + "]");
            MathGuards.requireBinaryOutcome(outcomes[i], "outcomes[" + i + "]");
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> Double.compare(probs[i], probs[j]));

        int effectiveBins = Math.min(numBins, n);
        List<ReliabilityBin> bins = new ArrayList<>(effectiveBins);
        double ece = 0.0;
        double mce = 0.0;
        double rmsSum = 0.0;

        for (int b = 0; b < effectiveBins; b++) {
            int start = (int) ((long) b * n / effectiveBins);
            int end = (int) ((long) (b + 1) * n / effectiveBins);
            int count = end - start;
            if (count <= 0) {
                continue;
            }
            double sumP = 0.0;
            double sumY = 0.0;
            double lo = probs[order[start]];
            double hi = probs[order[end - 1]];
            for (int k = start; k < end; k++) {
                int idx = order[k];
                sumP += probs[idx];
                sumY += outcomes[idx];
            }
            double meanP = sumP / count;
            double meanY = sumY / count;
            double gap = Math.abs(meanP - meanY);
            double weight = (double) count / n;
            ece += weight * gap;
            mce = Math.max(mce, gap);
            rmsSum += weight * gap * gap;
            bins.add(new ReliabilityBin(b, lo, hi, count, meanP, meanY, gap));
        }
        return new AdaptiveSummary(ece, mce, Math.sqrt(rmsSum), n, bins);
    }

    /**
     * Murphy (1973) decomposition: Brier = Reliability - Resolution + Uncertainty.
     */
    public static BrierDecomposition brierDecomposition(double[] probs, double[] outcomes, int numBins) {
        AdaptiveSummary adaptive = evaluate(probs, outcomes, numBins);
        double sumY = 0.0;
        double brierSum = 0.0;
        for (int i = 0; i < outcomes.length; i++) {
            sumY += outcomes[i];
            double d = probs[i] - outcomes[i];
            brierSum += d * d;
        }
        int n = outcomes.length;
        double baseRate = sumY / n;
        double uncertainty = baseRate * (1.0 - baseRate);
        double rel = 0.0;
        double res = 0.0;
        for (ReliabilityBin bin : adaptive.bins()) {
            double w = (double) bin.count() / n;
            double dRel = bin.meanPredicted() - bin.meanObserved();
            double dRes = bin.meanObserved() - baseRate;
            rel += w * dRel * dRel;
            res += w * dRes * dRes;
        }
        return new BrierDecomposition(brierSum / n, rel, res, uncertainty, baseRate, adaptive.bins().size());
    }
}
