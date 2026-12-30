package com.grindbandit.analytics;

import java.util.Arrays;

/**
 * Evaluates uplift models using Qini curves, AUUC (Area Under the Uplift Curve),
 * cumulative gain curves, and decile-level incremental response tables.
 */
public final class UpliftCurveEvaluator {

    public static final class UpliftResult {
        public final double[] fractions;
        public final double[] qiniValues;
        public final double[] cumulativeUplift;
        public final double qiniCoefficient;
        public final double auuc;
        public final double overallAte;

        public UpliftResult(
                double[] fractions,
                double[] qiniValues,
                double[] cumulativeUplift,
                double qiniCoefficient,
                double auuc,
                double overallAte) {
            this.fractions = fractions;
            this.qiniValues = qiniValues;
            this.cumulativeUplift = cumulativeUplift;
            this.qiniCoefficient = qiniCoefficient;
            this.auuc = auuc;
            this.overallAte = overallAte;
        }
    }

    public static final class DecileRow {
        public final int decile;
        public final int treatedCount;
        public final int controlCount;
        public final double treatedMean;
        public final double controlMean;
        public final double uplift;
        public final double meanScore;

        public DecileRow(
                int decile,
                int treatedCount,
                int controlCount,
                double treatedMean,
                double controlMean,
                double uplift,
                double meanScore) {
            this.decile = decile;
            this.treatedCount = treatedCount;
            this.controlCount = controlCount;
            this.treatedMean = treatedMean;
            this.controlMean = controlMean;
            this.uplift = uplift;
            this.meanScore = meanScore;
        }
    }

    private UpliftCurveEvaluator() {}

    public static UpliftResult evaluate(double[] scores, int[] treatment, double[] outcome, int numPoints) {
        int n = scores.length;
        if (n == 0 || treatment.length != n || outcome.length != n) {
            throw new IllegalArgumentException("Input arrays must be non-empty and of equal length");
        }
        int bins = Math.max(2, numPoints);

        Integer[] order = new Integer[n];
        double totalT = 0.0;
        double totalC = 0.0;
        double sumYT = 0.0;
        double sumYC = 0.0;
        for (int i = 0; i < n; i++) {
            order[i] = i;
            if (treatment[i] == 1) {
                totalT += 1.0;
                sumYT += outcome[i];
            } else {
                totalC += 1.0;
                sumYC += outcome[i];
            }
        }
        Arrays.sort(order, (a, b) -> {
            int cmp = Double.compare(scores[b], scores[a]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });

        double rateT = totalT > 0 ? sumYT / totalT : 0.0;
        double rateC = totalC > 0 ? sumYC / totalC : 0.0;
        double overallAte = rateT - rateC;

        double[] fractions = new double[bins + 1];
        double[] qini = new double[bins + 1];
        double[] cumUplift = new double[bins + 1];

        double cumT = 0.0;
        double cumC = 0.0;
        double cumYT = 0.0;
        double cumYC = 0.0;
        int cursor = 0;

        for (int b = 1; b <= bins; b++) {
            int target = (int) Math.round((double) b * n / bins);
            while (cursor < target) {
                int idx = order[cursor++];
                if (treatment[idx] == 1) {
                    cumT += 1.0;
                    cumYT += outcome[idx];
                } else {
                    cumC += 1.0;
                    cumYC += outcome[idx];
                }
            }
            fractions[b] = (double) cursor / n;
            double scaledControl = cumT > 0 && cumC > 0 ? cumYC * (cumT / cumC) : 0.0;
            qini[b] = cumYT - scaledControl;
            double tMean = cumT > 0 ? cumYT / cumT : 0.0;
            double cMean = cumC > 0 ? cumYC / cumC : 0.0;
            cumUplift[b] = (tMean - cMean) * fractions[b];
        }

        double qiniArea = trapezoid(fractions, qini);
        double randomQiniArea = 0.5 * qini[bins];
        double qiniCoeff = qiniArea - randomQiniArea;
        double auuc = trapezoid(fractions, cumUplift) - 0.5 * cumUplift[bins];

        return new UpliftResult(fractions, qini, cumUplift, qiniCoeff, auuc, overallAte);
    }

    public static DecileRow[] computeDeciles(double[] scores, int[] treatment, double[] outcome, int numBuckets) {
        int n = scores.length;
        int k = Math.max(1, Math.min(numBuckets, n));
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> {
            int cmp = Double.compare(scores[b], scores[a]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });

        DecileRow[] rows = new DecileRow[k];
        for (int d = 0; d < k; d++) {
            int start = (int) Math.floor((double) d * n / k);
            int end = (int) Math.floor((double) (d + 1) * n / k);
            int tCnt = 0;
            int cCnt = 0;
            double tSum = 0.0;
            double cSum = 0.0;
            double sSum = 0.0;
            int total = 0;

            for (int i = start; i < end; i++) {
                int idx = order[i];
                sSum += scores[idx];
                total++;
                if (treatment[idx] == 1) {
                    tCnt++;
                    tSum += outcome[idx];
                } else {
                    cCnt++;
                    cSum += outcome[idx];
                }
            }
            double tMean = tCnt > 0 ? tSum / tCnt : 0.0;
            double cMean = cCnt > 0 ? cSum / cCnt : 0.0;
            double sMean = total > 0 ? sSum / total : 0.0;
            rows[d] = new DecileRow(d + 1, tCnt, cCnt, tMean, cMean, tMean - cMean, sMean);
        }
        return rows;
    }

    public static double optimalTargetingFraction(UpliftResult result) {
        double bestVal = Double.NEGATIVE_INFINITY;
        double bestFrac = 0.0;
        for (int i = 0; i < result.fractions.length; i++) {
            if (result.qiniValues[i] > bestVal) {
                bestVal = result.qiniValues[i];
                bestFrac = result.fractions[i];
            }
        }
        return bestFrac;
    }

    private static double trapezoid(double[] x, double[] y) {
        double area = 0.0;
        for (int i = 0; i < x.length - 1; i++) {
            area += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]);
        }
        return area;
    }
}
