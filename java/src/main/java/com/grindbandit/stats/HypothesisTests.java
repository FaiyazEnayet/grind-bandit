package com.grindbandit.stats;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import java.util.Arrays;

/**
 * Parametric and non-parametric hypothesis tests for policy evaluation,
 * calibration comparisons, and paired experiment audits.
 */
public final class HypothesisTests {

    public record TestResult(
            String testName,
            double statistic,
            double pValue,
            double degreesOfFreedom,
            double estimate,
            double ciLower,
            double ciUpper,
            boolean rejectAt05) {
    }

    private HypothesisTests() {
    }

    /**
     * One-sample two-sided Student t-test against H0: mean = mu0.
     */
    public static TestResult oneSampleTTest(double[] sample, double mu0, double alpha) {
        MathGuards.requireNonEmpty(sample, "sample");
        MathGuards.requireFinite(mu0, "mu0");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        int n = sample.length;
        if (n < 2) {
            throw new IllegalArgumentException("sample must have at least 2 observations");
        }
        double mean = DescriptiveStats.mean(sample);
        double sd = DescriptiveStats.sampleStdDev(sample);
        double se = sd / Math.sqrt(n);
        double df = n - 1.0;
        double t;
        double p;
        if (se == 0.0) {
            t = mean == mu0 ? 0.0 : Math.copySign(Double.POSITIVE_INFINITY, mean - mu0);
            p = mean == mu0 ? 1.0 : 0.0;
        } else {
            t = (mean - mu0) / se;
            p = 2.0 * (1.0 - ProbabilityDistributions.studentTCdf(Math.abs(t), df));
        }
        double tCrit = ProbabilityDistributions.studentTInvCdf(1.0 - 0.5 * alpha, df);
        return new TestResult(
                "one_sample_t",
                t,
                MathGuards.clamp(p, 0.0, 1.0),
                df,
                mean,
                mean - tCrit * se,
                mean + tCrit * se,
                p < 0.05);
    }

    /**
     * Paired two-sided t-test on differences (a[i] - b[i]).
     */
    public static TestResult pairedTTest(double[] a, double[] b, double alpha) {
        MathGuards.requireSameLength(a, b, "a", "b");
        double[] diffs = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            diffs[i] = MathGuards.requireFinite(a[i], "a[" + i + "]")
                    - MathGuards.requireFinite(b[i], "b[" + i + "]");
        }
        TestResult base = oneSampleTTest(diffs, 0.0, alpha);
        return new TestResult(
                "paired_t",
                base.statistic(),
                base.pValue(),
                base.degreesOfFreedom(),
                base.estimate(),
                base.ciLower(),
                base.ciUpper(),
                base.rejectAt05());
    }

    /**
     * Welch two-sample two-sided t-test (unequal variances).
     */
    public static TestResult welchTTest(double[] a, double[] b, double alpha) {
        MathGuards.requireNonEmpty(a, "a");
        MathGuards.requireNonEmpty(b, "b");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        if (a.length < 2 || b.length < 2) {
            throw new IllegalArgumentException("Each sample must have at least 2 observations");
        }
        double meanA = DescriptiveStats.mean(a);
        double meanB = DescriptiveStats.mean(b);
        double varA = DescriptiveStats.sampleVariance(a);
        double varB = DescriptiveStats.sampleVariance(b);
        double seA = varA / a.length;
        double seB = varB / b.length;
        double seSum = seA + seB;
        double diff = meanA - meanB;
        if (seSum == 0.0) {
            double t = diff == 0.0 ? 0.0 : Math.copySign(Double.POSITIVE_INFINITY, diff);
            double p = diff == 0.0 ? 1.0 : 0.0;
            return new TestResult("welch_t", t, p, a.length + b.length - 2.0, diff, diff, diff, p < 0.05);
        }
        double se = Math.sqrt(seSum);
        double t = diff / se;
        double denom = (seA * seA) / (a.length - 1.0) + (seB * seB) / (b.length - 1.0);
        double df = (seSum * seSum) / denom;
        double p = 2.0 * (1.0 - ProbabilityDistributions.studentTCdf(Math.abs(t), df));
        double tCrit = ProbabilityDistributions.studentTInvCdf(1.0 - 0.5 * alpha, df);
        return new TestResult(
                "welch_t",
                t,
                MathGuards.clamp(p, 0.0, 1.0),
                df,
                diff,
                diff - tCrit * se,
                diff + tCrit * se,
                p < 0.05);
    }

    /**
     * Two-proportion pooled z-test (two-sided).
     */
    public static TestResult twoProportionZTest(int s1, int n1, int s2, int n2, double alpha) {
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        if (n1 <= 0 || n2 <= 0 || s1 < 0 || s1 > n1 || s2 < 0 || s2 > n2) {
            throw new IllegalArgumentException("Invalid proportion counts");
        }
        double p1 = (double) s1 / n1;
        double p2 = (double) s2 / n2;
        double diff = p1 - p2;
        double pooled = (double) (s1 + s2) / (n1 + n2);
        double sePooled = Math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2));
        double seUnpooled = Math.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2);
        double z = sePooled == 0.0 ? 0.0 : diff / sePooled;
        double pVal = sePooled == 0.0 ? (diff == 0.0 ? 1.0 : 0.0) : 2.0 * (1.0 - SpecialFunctions.normCdf(Math.abs(z)));
        double zCrit = SpecialFunctions.normInv(1.0 - 0.5 * alpha);
        return new TestResult(
                "two_proportion_z",
                z,
                MathGuards.clamp(pVal, 0.0, 1.0),
                Double.POSITIVE_INFINITY,
                diff,
                diff - zCrit * seUnpooled,
                diff + zCrit * seUnpooled,
                pVal < 0.05);
    }

    /**
     * Mann-Whitney U test with tie correction and normal approximation.
     */
    public static TestResult mannWhitneyU(double[] a, double[] b) {
        MathGuards.requireNonEmpty(a, "a");
        MathGuards.requireNonEmpty(b, "b");
        int n1 = a.length;
        int n2 = b.length;
        int n = n1 + n2;
        double[] combined = new double[n];
        int[] group = new int[n];
        for (int i = 0; i < n1; i++) {
            combined[i] = MathGuards.requireFinite(a[i], "a[" + i + "]");
            group[i] = 0;
        }
        for (int i = 0; i < n2; i++) {
            combined[n1 + i] = MathGuards.requireFinite(b[i], "b[" + i + "]");
            group[n1 + i] = 1;
        }

        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> Double.compare(combined[i], combined[j]));

        double[] ranks = new double[n];
        double tieCorrection = 0.0;
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && combined[order[j + 1]] == combined[order[i]]) {
                j++;
            }
            double avgRank = 0.5 * (i + j) + 1.0;
            for (int k = i; k <= j; k++) {
                ranks[order[k]] = avgRank;
            }
            int t = j - i + 1;
            if (t > 1) {
                tieCorrection += (double) t * t * t - t;
            }
            i = j + 1;
        }

        double r1 = 0.0;
        for (int idx = 0; idx < n; idx++) {
            if (group[idx] == 0) {
                r1 += ranks[idx];
            }
        }
        double u1 = r1 - n1 * (n1 + 1.0) * 0.5;
        double meanU = n1 * n2 * 0.5;
        double varU = (n1 * n2 / 12.0) * ((n + 1.0) - tieCorrection / (n * (n - 1.0)));
        double z = varU <= 0.0 ? 0.0 : (u1 - meanU) / Math.sqrt(varU);
        double pVal = varU <= 0.0 ? 1.0 : 2.0 * (1.0 - SpecialFunctions.normCdf(Math.abs(z)));
        return new TestResult(
                "mann_whitney_u",
                u1,
                MathGuards.clamp(pVal, 0.0, 1.0),
                Double.POSITIVE_INFINITY,
                u1 / (n1 * n2),
                Double.NaN,
                Double.NaN,
                pVal < 0.05);
    }

    /**
     * Pearson chi-squared goodness-of-fit test.
     */
    public static TestResult chiSquaredGoodnessOfFit(double[] observed, double[] expected) {
        MathGuards.requireSameLength(observed, expected, "observed", "expected");
        if (observed.length < 2) {
            throw new IllegalArgumentException("At least 2 categories required");
        }
        double stat = 0.0;
        for (int i = 0; i < observed.length; i++) {
            double o = MathGuards.requireNonNegative(observed[i], "observed[" + i + "]");
            double e = MathGuards.requirePositive(expected[i], "expected[" + i + "]");
            double d = o - e;
            stat += (d * d) / e;
        }
        double df = observed.length - 1.0;
        double pVal = 1.0 - ProbabilityDistributions.chiSquaredCdf(stat, df);
        return new TestResult(
                "chi_squared_gof",
                stat,
                MathGuards.clamp(pVal, 0.0, 1.0),
                df,
                stat,
                Double.NaN,
                Double.NaN,
                pVal < 0.05);
    }

    /**
     * Two-sample Kolmogorov-Smirnov test using asymptotic survival formula.
     */
    public static TestResult kolmogorovSmirnovTwoSample(double[] a, double[] b) {
        MathGuards.requireNonEmpty(a, "a");
        MathGuards.requireNonEmpty(b, "b");
        double[] sa = a.clone();
        double[] sb = b.clone();
        Arrays.sort(sa);
        Arrays.sort(sb);
        int i = 0;
        int j = 0;
        double dMax = 0.0;
        while (i < sa.length && j < sb.length) {
            double val = Math.min(sa[i], sb[j]);
            while (i < sa.length && sa[i] <= val) {
                i++;
            }
            while (j < sb.length && sb[j] <= val) {
                j++;
            }
            double cdfA = (double) i / sa.length;
            double cdfB = (double) j / sb.length;
            dMax = Math.max(dMax, Math.abs(cdfA - cdfB));
        }
        double ne = Math.sqrt(((double) sa.length * sb.length) / (sa.length + sb.length));
        double lam = (ne + 0.12 + 0.11 / ne) * dMax;
        double pVal = ksSurvival(lam);
        return new TestResult(
                "ks_two_sample",
                dMax,
                MathGuards.clamp(pVal, 0.0, 1.0),
                Double.POSITIVE_INFINITY,
                dMax,
                Double.NaN,
                Double.NaN,
                pVal < 0.05);
    }

    private static double ksSurvival(double lambda) {
        if (lambda <= 0.0) {
            return 1.0;
        }
        double sum = 0.0;
        double prev = 0.0;
        for (int k = 1; k <= 100; k++) {
            double term = (k % 2 == 1 ? 2.0 : -2.0) * Math.exp(-2.0 * k * k * lambda * lambda);
            sum += term;
            if (Math.abs(term) <= 1e-12 * Math.abs(sum) || Math.abs(term) <= 1e-12 * Math.abs(prev)) {
                break;
            }
            prev = term;
        }
        return MathGuards.clamp(sum, 0.0, 1.0);
    }

    /**
     * Exact McNemar test for paired binary outcomes (b = A correct & B wrong, c = A wrong & B correct).
     */
    public static TestResult mcNemarExact(int b, int c) {
        if (b < 0 || c < 0) {
            throw new IllegalArgumentException("Discordant counts must be non-negative");
        }
        int n = b + c;
        if (n == 0) {
            return new TestResult("mcnemar_exact", 0.0, 1.0, 1.0, 1.0, Double.NaN, Double.NaN, false);
        }
        int k = Math.min(b, c);
        double pOneTail = ProbabilityDistributions.binomialCdf(k, n, 0.5);
        double pVal = Math.min(1.0, 2.0 * pOneTail);
        double chi2 = Math.pow(Math.max(0.0, Math.abs(b - c) - 1.0), 2.0) / n;
        double oddsRatio = c == 0 ? Double.POSITIVE_INFINITY : (double) b / c;
        return new TestResult(
                "mcnemar_exact",
                chi2,
                MathGuards.clamp(pVal, 0.0, 1.0),
                1.0,
                oddsRatio,
                Double.NaN,
                Double.NaN,
                pVal < 0.05);
    }

    /**
     * Computes Cohen's d effect size for two independent samples.
     */
    public static double cohensD(double[] a, double[] b) {
        MathGuards.requireNonEmpty(a, "a");
        MathGuards.requireNonEmpty(b, "b");
        if (a.length < 2 || b.length < 2) {
            throw new IllegalArgumentException("Each sample must have at least 2 observations");
        }
        double varA = DescriptiveStats.sampleVariance(a);
        double varB = DescriptiveStats.sampleVariance(b);
        double pooledVar = ((a.length - 1.0) * varA + (b.length - 1.0) * varB) / (a.length + b.length - 2.0);
        if (pooledVar <= 0.0) {
            return 0.0;
        }
        return (DescriptiveStats.mean(a) - DescriptiveStats.mean(b)) / Math.sqrt(pooledVar);
    }
}
