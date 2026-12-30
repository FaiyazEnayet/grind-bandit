package com.grindbandit.experiment.ab;

import java.util.Arrays;
import java.util.Random;

/**
 * Non-parametric percentile bootstrap confidence interval estimator for
 * two-sample mean differences in A/B experiments and OPE comparisons.
 */
public final class BootstrapDiffEstimator {

    public static final class Interval {
        public final double pointEstimate;
        public final double lower;
        public final double upper;
        public final double standardError;
        public final double pValueTwoSided;

        public Interval(double pointEstimate, double lower, double upper,
                        double standardError, double pValueTwoSided) {
            this.pointEstimate = pointEstimate;
            this.lower = lower;
            this.upper = upper;
            this.standardError = standardError;
            this.pValueTwoSided = pValueTwoSided;
        }
    }

    private BootstrapDiffEstimator() {}

    public static Interval estimate(double[] control, double[] treatment,
                                    int resamples, double alpha, long seed) {
        int nc = control.length;
        int nt = treatment.length;
        if (nc == 0 || nt == 0 || resamples < 10) {
            throw new IllegalArgumentException("Non-empty samples and >= 10 resamples required");
        }
        double obsDiff = mean(treatment) - mean(control);
        Random rng = new Random(seed);
        double[] diffs = new double[resamples];
        int crossZero = 0;
        double sum = 0.0;

        for (int b = 0; b < resamples; b++) {
            double sc = 0.0;
            for (int i = 0; i < nc; i++) sc += control[rng.nextInt(nc)];
            double st = 0.0;
            for (int i = 0; i < nt; i++) st += treatment[rng.nextInt(nt)];
            double d = (st / nt) - (sc / nc);
            diffs[b] = d;
            sum += d;
            if ((obsDiff >= 0.0 && d <= 0.0) || (obsDiff < 0.0 && d >= 0.0)) crossZero++;
        }

        Arrays.sort(diffs);
        int loIdx = Math.max(0, (int) Math.floor((alpha / 2.0) * resamples));
        int hiIdx = Math.min(resamples - 1, (int) Math.ceil((1.0 - alpha / 2.0) * resamples) - 1);
        double bootMean = sum / resamples;
        double ss = 0.0;
        for (double d : diffs) {
            double e = d - bootMean;
            ss += e * e;
        }
        double se = Math.sqrt(ss / Math.max(1, resamples - 1));
        double pVal = Math.min(1.0, 2.0 * (double) crossZero / resamples);
        return new Interval(obsDiff, diffs[loIdx], diffs[hiIdx], se, pVal);
    }

    private static double mean(double[] arr) {
        double s = 0.0;
        for (double v : arr) s += v;
        return s / arr.length;
    }
}
