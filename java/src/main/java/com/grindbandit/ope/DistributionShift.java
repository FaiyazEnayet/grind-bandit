package com.grindbandit.ope;

import com.grindbandit.math.MathGuards;
import java.util.Arrays;

/**
 * Covariate and propensity distribution-shift diagnostics: Population Stability
 * Index (PSI), two-sample Kolmogorov-Smirnov statistic, Jensen-Shannon
 * divergence, and KL divergence.
 */
public final class DistributionShift {

    public record ShiftReport(
            double psi,
            double ksStatistic,
            double jensenShannon,
            String severity) {
    }

    private DistributionShift() {
    }

    /**
     * Population Stability Index (PSI) across equal-width quantile bins derived
     * from {@code baseline}. Standard thresholds: {@code < 0.1} stable,
     * {@code 0.1-0.25} moderate shift, {@code >= 0.25} significant shift.
     */
    public static double populationStabilityIndex(double[] baseline, double[] current, int bins) {
        MathGuards.requireNonEmpty(baseline, "baseline");
        MathGuards.requireNonEmpty(current, "current");
        MathGuards.requireAtLeast(bins, 2, "bins");

        double[] sortedBase = Arrays.copyOf(baseline, baseline.length);
        Arrays.sort(sortedBase);
        double[] edges = new double[bins - 1];
        for (int b = 1; b < bins; b++) {
            int idx = Math.min(sortedBase.length - 1, (int) ((double) b * sortedBase.length / bins));
            edges[b - 1] = sortedBase[idx];
        }

        double[] baseHist = histogram(baseline, edges, bins);
        double[] currHist = histogram(current, edges, bins);
        double eps = 1e-6;
        double psi = 0.0;
        for (int i = 0; i < bins; i++) {
            double p = Math.max(baseHist[i], eps);
            double q = Math.max(currHist[i], eps);
            psi += (q - p) * Math.log(q / p);
        }
        return psi;
    }

    /**
     * Two-sample Kolmogorov-Smirnov statistic {@code sup_x |F(x) - G(x)|}.
     */
    public static double ksStatistic(double[] sampleA, double[] sampleB) {
        MathGuards.requireNonEmpty(sampleA, "sampleA");
        MathGuards.requireNonEmpty(sampleB, "sampleB");
        double[] a = Arrays.copyOf(sampleA, sampleA.length);
        double[] b = Arrays.copyOf(sampleB, sampleB.length);
        Arrays.sort(a);
        Arrays.sort(b);

        int ia = 0;
        int ib = 0;
        double maxDiff = 0.0;
        while (ia < a.length && ib < b.length) {
            double val = Math.min(a[ia], b[ib]);
            while (ia < a.length && a[ia] <= val) {
                ia++;
            }
            while (ib < b.length && b[ib] <= val) {
                ib++;
            }
            double fa = (double) ia / a.length;
            double fb = (double) ib / b.length;
            maxDiff = Math.max(maxDiff, Math.abs(fa - fb));
        }
        return maxDiff;
    }

    public static double klDivergence(double[] p, double[] q, double eps) {
        MathGuards.requireSameLength(p, q, "p", "q");
        MathGuards.requirePositive(eps, "eps");
        double kl = 0.0;
        for (int i = 0; i < p.length; i++) {
            double pi = Math.max(p[i], eps);
            double qi = Math.max(q[i], eps);
            kl += pi * Math.log(pi / qi);
        }
        return kl;
    }

    public static double jensenShannonDivergence(double[] p, double[] q) {
        MathGuards.requireSameLength(p, q, "p", "q");
        double[] m = new double[p.length];
        for (int i = 0; i < p.length; i++) {
            m[i] = 0.5 * (p[i] + q[i]);
        }
        return 0.5 * klDivergence(p, m, 1e-12) + 0.5 * klDivergence(q, m, 1e-12);
    }

    public static ShiftReport compare(double[] baseline, double[] current, int bins) {
        double psi = populationStabilityIndex(baseline, current, bins);
        double ks = ksStatistic(baseline, current);

        double[] sortedBase = Arrays.copyOf(baseline, baseline.length);
        Arrays.sort(sortedBase);
        double[] edges = new double[bins - 1];
        for (int b = 1; b < bins; b++) {
            int idx = Math.min(sortedBase.length - 1, (int) ((double) b * sortedBase.length / bins));
            edges[b - 1] = sortedBase[idx];
        }
        double[] hBase = histogram(baseline, edges, bins);
        double[] hCurr = histogram(current, edges, bins);
        double js = jensenShannonDivergence(hBase, hCurr);

        String severity = psi >= 0.25 ? "significant" : (psi >= 0.10 ? "moderate" : "stable");
        return new ShiftReport(psi, ks, js, severity);
    }

    private static double[] histogram(double[] values, double[] edges, int bins) {
        double[] counts = new double[bins];
        for (double v : values) {
            int bin = 0;
            while (bin < edges.length && v > edges[bin]) {
                bin++;
            }
            counts[bin] += 1.0;
        }
        for (int i = 0; i < bins; i++) {
            counts[i] /= values.length;
        }
        return counts;
    }
}
