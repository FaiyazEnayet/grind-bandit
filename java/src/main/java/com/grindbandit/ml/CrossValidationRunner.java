package com.grindbandit.ml;

import com.grindbandit.data.StratifiedSplitter;
import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.List;
import java.util.function.ToDoubleBiFunction;

/**
 * Deterministic k-fold cross-validation harness aggregating fold scores into
 * mean, standard deviation, min, max, and 95% confidence interval.
 */
public final class CrossValidationRunner {

    public record CvSummary(
            double[] foldScores,
            double mean,
            double stdDev,
            double min,
            double max,
            double ciLower,
            double ciUpper) {
    }

    private CrossValidationRunner() {
    }

    public static CvSummary evaluateStratified(
            int[] labels,
            int numFolds,
            long seed,
            ToDoubleBiFunction<int[], int[]> foldScorer) {
        MathGuards.requireNonNull(labels, "labels");
        MathGuards.requireNonNull(foldScorer, "foldScorer");
        List<StratifiedSplitter.Split> splits = StratifiedSplitter.kFold(labels, numFolds, seed);
        double[] scores = new double[splits.size()];
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < splits.size(); i++) {
            StratifiedSplitter.Split sp = splits.get(i);
            double s = MathGuards.requireFinite(foldScorer.applyAsDouble(sp.trainIndices(), sp.testIndices()),
                    "foldScore[" + i + "]");
            scores[i] = s;
            min = Math.min(min, s);
            max = Math.max(max, s);
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(scores);
        double sd = scores.length > 1 ? DescriptiveStats.sampleStdDev(scores) : 0.0;
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        double[] ci = DescriptiveStats.normalCi95(stats.mean(), se);
        return new CvSummary(scores, stats.mean(), sd, min, max, ci[0], ci[1]);
    }
}
