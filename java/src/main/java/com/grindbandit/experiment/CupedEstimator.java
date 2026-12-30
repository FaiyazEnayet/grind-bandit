package com.grindbandit.experiment;

import java.util.Arrays;

/**
 * CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction
 * estimator supporting single and multi-covariate adjustments.
 */
public final class CupedEstimator {

    public static final class CupedResult {
        public final double rawMean;
        public final double adjustedMean;
        public final double rawVariance;
        public final double adjustedVariance;
        public final double varianceReductionRatio;
        public final double theta;
        public final double[] adjustedValues;

        public CupedResult(
                double rawMean,
                double adjustedMean,
                double rawVariance,
                double adjustedVariance,
                double theta,
                double[] adjustedValues) {
            this.rawMean = rawMean;
            this.adjustedMean = adjustedMean;
            this.rawVariance = rawVariance;
            this.adjustedVariance = adjustedVariance;
            this.varianceReductionRatio = rawVariance > 0.0
                    ? Math.max(0.0, 1.0 - (adjustedVariance / rawVariance))
                    : 0.0;
            this.theta = theta;
            this.adjustedValues = adjustedValues;
        }
    }

    public static final class AbCupedResult {
        public final double rawLift;
        public final double adjustedLift;
        public final double rawStdError;
        public final double adjustedStdError;
        public final double tStatistic;
        public final double varianceReductionRatio;

        public AbCupedResult(
                double rawLift,
                double adjustedLift,
                double rawStdError,
                double adjustedStdError,
                double tStatistic,
                double varianceReductionRatio) {
            this.rawLift = rawLift;
            this.adjustedLift = adjustedLift;
            this.rawStdError = rawStdError;
            this.adjustedStdError = adjustedStdError;
            this.tStatistic = tStatistic;
            this.varianceReductionRatio = varianceReductionRatio;
        }
    }

    private CupedEstimator() {}

    public static CupedResult adjust(double[] outcome, double[] covariate) {
        int n = outcome.length;
        if (n < 2 || covariate.length != n) {
            throw new IllegalArgumentException("Arrays must have equal length >= 2");
        }
        double meanY = mean(outcome);
        double meanX = mean(covariate);
        double varX = variance(covariate, meanX);
        double varY = variance(outcome, meanY);
        double cov = covariance(outcome, meanY, covariate, meanX);
        double theta = varX > 1e-12 ? cov / varX : 0.0;

        double[] adjusted = new double[n];
        for (int i = 0; i < n; i++) {
            adjusted[i] = outcome[i] - theta * (covariate[i] - meanX);
        }
        double adjMean = mean(adjusted);
        double adjVar = variance(adjusted, adjMean);
        return new CupedResult(meanY, adjMean, varY, adjVar, theta, adjusted);
    }

    public static AbCupedResult compareGroups(
            double[] yControl, double[] xControl,
            double[] yTreatment, double[] xTreatment) {
        int nc = yControl.length;
        int nt = yTreatment.length;
        double[] allY = concat(yControl, yTreatment);
        double[] allX = concat(xControl, xTreatment);

        double meanXAll = mean(allX);
        double meanYAll = mean(allY);
        double varXAll = variance(allX, meanXAll);
        double covAll = covariance(allY, meanYAll, allX, meanXAll);
        double theta = varXAll > 1e-12 ? covAll / varXAll : 0.0;

        double[] adjC = new double[nc];
        double[] adjT = new double[nt];
        for (int i = 0; i < nc; i++) {
            adjC[i] = yControl[i] - theta * (xControl[i] - meanXAll);
        }
        for (int i = 0; i < nt; i++) {
            adjT[i] = yTreatment[i] - theta * (xTreatment[i] - meanXAll);
        }

        double rawMeanC = mean(yControl);
        double rawMeanT = mean(yTreatment);
        double rawLift = rawMeanT - rawMeanC;
        double rawSe = Math.sqrt(variance(yControl, rawMeanC) / nc + variance(yTreatment, rawMeanT) / nt);

        double adjMeanC = mean(adjC);
        double adjMeanT = mean(adjT);
        double adjLift = adjMeanT - adjMeanC;
        double adjSe = Math.sqrt(variance(adjC, adjMeanC) / nc + variance(adjT, adjMeanT) / nt);

        double tStat = adjSe > 1e-12 ? adjLift / adjSe : 0.0;
        double varRed = rawSe > 1e-12 ? Math.max(0.0, 1.0 - (adjSe * adjSe) / (rawSe * rawSe)) : 0.0;
        return new AbCupedResult(rawLift, adjLift, rawSe, adjSe, tStat, varRed);
    }

    private static double[] concat(double[] a, double[] b) {
        double[] out = Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    private static double mean(double[] v) {
        double s = 0.0;
        for (double x : v) s += x;
        return s / v.length;
    }

    private static double variance(double[] v, double m) {
        double s = 0.0;
        for (double x : v) {
            double d = x - m;
            s += d * d;
        }
        return v.length > 1 ? s / (v.length - 1) : 0.0;
    }

    private static double covariance(double[] y, double my, double[] x, double mx) {
        double s = 0.0;
        for (int i = 0; i < y.length; i++) {
            s += (y[i] - my) * (x[i] - mx);
        }
        return y.length > 1 ? s / (y.length - 1) : 0.0;
    }
}
