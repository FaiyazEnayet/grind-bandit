package com.grindbandit.stats.hypothesis;

import com.grindbandit.math.special.SpecialFunctions;
import java.util.Arrays;

/**
 * One-way analysis of variance (ANOVA) across two or more independent groups
 * with exact F-statistic, degrees of freedom, effect size (eta-squared),
 * and upper-tail p-value via the regularized incomplete beta function.
 */
public final class AnovaOneWay {

    public static final class Result {
        public final double fStatistic;
        public final int dfBetween;
        public final int dfWithin;
        public final double ssBetween;
        public final double ssWithin;
        public final double msBetween;
        public final double msWithin;
        public final double etaSquared;
        public final double omegaSquared;
        public final double pValue;

        public Result(double fStatistic, int dfBetween, int dfWithin,
                      double ssBetween, double ssWithin,
                      double msBetween, double msWithin,
                      double etaSquared, double omegaSquared, double pValue) {
            this.fStatistic = fStatistic;
            this.dfBetween = dfBetween;
            this.dfWithin = dfWithin;
            this.ssBetween = ssBetween;
            this.ssWithin = ssWithin;
            this.msBetween = msBetween;
            this.msWithin = msWithin;
            this.etaSquared = etaSquared;
            this.omegaSquared = omegaSquared;
            this.pValue = pValue;
        }
    }

    private AnovaOneWay() {}

    public static Result test(double[][] groups) {
        if (groups == null || groups.length < 2) {
            throw new IllegalArgumentException("At least two groups are required");
        }
        int k = groups.length;
        int totalN = 0;
        double grandSum = 0.0;
        double[] groupMeans = new double[k];
        int[] groupCounts = new int[k];

        for (int g = 0; g < k; g++) {
            double[] arr = groups[g];
            if (arr == null || arr.length == 0) {
                throw new IllegalArgumentException("Group " + g + " must be non-empty");
            }
            double s = 0.0;
            for (double v : arr) s += v;
            groupCounts[g] = arr.length;
            groupMeans[g] = s / arr.length;
            grandSum += s;
            totalN += arr.length;
        }
        if (totalN <= k) {
            throw new IllegalArgumentException("Total sample size must exceed group count");
        }

        double grandMean = grandSum / totalN;
        double ssBetween = 0.0;
        double ssWithin = 0.0;
        for (int g = 0; g < k; g++) {
            double diff = groupMeans[g] - grandMean;
            ssBetween += groupCounts[g] * diff * diff;
            for (double v : groups[g]) {
                double e = v - groupMeans[g];
                ssWithin += e * e;
            }
        }

        int dfBetween = k - 1;
        int dfWithin = totalN - k;
        double msBetween = ssBetween / dfBetween;
        double msWithin = ssWithin / dfWithin;
        double fStat = msWithin <= 1e-18 ? (msBetween <= 1e-18 ? 0.0 : Double.POSITIVE_INFINITY) : msBetween / msWithin;
        double ssTotal = ssBetween + ssWithin;
        double etaSq = ssTotal <= 1e-18 ? 0.0 : ssBetween / ssTotal;
        double omegaSq = ssTotal + msWithin <= 1e-18 ? 0.0
                : Math.max(0.0, (ssBetween - dfBetween * msWithin) / (ssTotal + msWithin));

        double pValue;
        if (!Double.isFinite(fStat)) {
            pValue = 0.0;
        } else if (fStat <= 0.0) {
            pValue = 1.0;
        } else {
            double x = dfWithin / (dfWithin + dfBetween * fStat);
            pValue = clamp01(SpecialFunctions.regularizedIncompleteBeta(0.5 * dfWithin, 0.5 * dfBetween, x));
        }
        return new Result(fStat, dfBetween, dfWithin, ssBetween, ssWithin, msBetween, msWithin, etaSq, omegaSq, pValue);
    }

    /**
     * Welch heteroscedastic one-way ANOVA for groups with unequal variances.
     */
    public static Result welchTest(double[][] groups) {
        if (groups == null || groups.length < 2) {
            throw new IllegalArgumentException("At least two groups are required");
        }
        int k = groups.length;
        double[] mean = new double[k];
        double[] var = new double[k];
        double[] w = new double[k];
        double wSum = 0.0;
        double weightedMeanSum = 0.0;
        int totalN = 0;

        for (int g = 0; g < k; g++) {
            double[] arr = groups[g];
            if (arr == null || arr.length < 2) {
                throw new IllegalArgumentException("Each group needs at least two observations for Welch ANOVA");
            }
            double s = 0.0;
            for (double v : arr) s += v;
            mean[g] = s / arr.length;
            double ss = 0.0;
            for (double v : arr) {
                double d = v - mean[g];
                ss += d * d;
            }
            var[g] = Math.max(1e-15, ss / (arr.length - 1));
            w[g] = arr.length / var[g];
            wSum += w[g];
            weightedMeanSum += w[g] * mean[g];
            totalN += arr.length;
        }

        double yBar = weightedMeanSum / wSum;
        double num = 0.0;
        double lambdaTerm = 0.0;
        for (int g = 0; g < k; g++) {
            double d = mean[g] - yBar;
            num += w[g] * d * d;
            double ratio = 1.0 - w[g] / wSum;
            lambdaTerm += (ratio * ratio) / (groups[g].length - 1);
        }
        double denomFactor = 3.0 * lambdaTerm / (k * k - 1.0);
        double fStat = (num / (k - 1.0)) / (1.0 + 2.0 * (k - 2.0) / (k * k - 1.0) * lambdaTerm);
        double df2 = denomFactor <= 1e-15 ? totalN - k : 1.0 / denomFactor;
        double x = df2 / (df2 + (k - 1.0) * fStat);
        double pVal = fStat <= 0.0 ? 1.0 : clamp01(SpecialFunctions.regularizedIncompleteBeta(0.5 * df2, 0.5 * (k - 1.0), x));
        double ssBetween = 0.0;
        double ssWithin = 0.0;
        double grandMean = Arrays.stream(groups).flatMapToDouble(Arrays::stream).average().orElse(0.0);
        for (int g = 0; g < k; g++) {
            double d = mean[g] - grandMean;
            ssBetween += groups[g].length * d * d;
            ssWithin += var[g] * (groups[g].length - 1);
        }
        double etaSq = (ssBetween + ssWithin) <= 1e-18 ? 0.0 : ssBetween / (ssBetween + ssWithin);
        return new Result(fStat, k - 1, (int) Math.max(1, Math.round(df2)),
                ssBetween, ssWithin, ssBetween / (k - 1), ssWithin / Math.max(1, totalN - k), etaSq, etaSq, pVal);
    }

    private static double clamp01(double v) {
        if (Double.isNaN(v)) return 0.0;
        return Math.max(0.0, Math.min(1.0, v));
    }
}
