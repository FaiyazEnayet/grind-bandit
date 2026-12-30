package com.grindbandit.stats;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Pure-Java implementations of common probability distributions (PDF, CDF,
 * inverse CDF where practical, log-PDF, mean, variance) with numerical guards.
 */
public final class ProbabilityDistributions {

    private static final double LANCZOS_G = 7.0;
    private static final double[] LANCZOS_COEFF = {
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    };

    private static final double EPS = 1e-12;
    private static final double FPMIN = 1e-300;
    private static final int MAX_ITER = 300;

    private ProbabilityDistributions() {
    }

    /**
     * Computes log(Gamma(z)) for positive real z via Lanczos approximation.
     */
    public static double logGamma(double z) {
        MathGuards.requirePositive(z, "z");
        if (z < 0.5) {
            return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1.0 - z);
        }
        double x = LANCZOS_COEFF[0];
        double zm1 = z - 1.0;
        for (int i = 1; i < LANCZOS_COEFF.length; i++) {
            x += LANCZOS_COEFF[i] / (zm1 + i);
        }
        double t = zm1 + LANCZOS_G + 0.5;
        return 0.5 * Math.log(2.0 * Math.PI) + (zm1 + 0.5) * Math.log(t) - t + Math.log(x);
    }

    public static double logBeta(double a, double b) {
        MathGuards.requirePositive(a, "a");
        MathGuards.requirePositive(b, "b");
        return logGamma(a) + logGamma(b) - logGamma(a + b);
    }

    public static double logFactorial(int n) {
        if (n < 0) {
            throw new IllegalArgumentException("n must be >= 0");
        }
        return logGamma(n + 1.0);
    }

    /**
     * Lower regularized incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a).
     */
    public static double regularizedGammaP(double a, double x) {
        MathGuards.requirePositive(a, "a");
        MathGuards.requireNonNegative(x, "x");
        if (x == 0.0) {
            return 0.0;
        }
        if (x < a + 1.0) {
            return gammaSeries(a, x);
        }
        return 1.0 - gammaContinuedFraction(a, x);
    }

    public static double regularizedGammaQ(double a, double x) {
        return MathGuards.clamp(1.0 - regularizedGammaP(a, x), 0.0, 1.0);
    }

    private static double gammaSeries(double a, double x) {
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        double gln = logGamma(a);
        for (int n = 1; n <= MAX_ITER; n++) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (Math.abs(del) < Math.abs(sum) * EPS) {
                return MathGuards.clamp(sum * Math.exp(-x + a * Math.log(x) - gln), 0.0, 1.0);
            }
        }
        return MathGuards.clamp(sum * Math.exp(-x + a * Math.log(x) - gln), 0.0, 1.0);
    }

    private static double gammaContinuedFraction(double a, double x) {
        double gln = logGamma(a);
        double b = x + 1.0 - a;
        double c = 1.0 / FPMIN;
        double d = 1.0 / (Math.abs(b) < FPMIN ? FPMIN : b);
        double h = d;
        for (int i = 1; i <= MAX_ITER; i++) {
            double an = -i * (i - a);
            b += 2.0;
            d = an * d + b;
            if (Math.abs(d) < FPMIN) {
                d = FPMIN;
            }
            c = b + an / c;
            if (Math.abs(c) < FPMIN) {
                c = FPMIN;
            }
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.abs(del - 1.0) < EPS) {
                break;
            }
        }
        return MathGuards.clamp(Math.exp(-x + a * Math.log(x) - gln) * h, 0.0, 1.0);
    }

    /**
     * Regularized incomplete beta function I_x(a, b) via Lentz continued fraction.
     */
    public static double regularizedBeta(double x, double a, double b) {
        MathGuards.requireProbability(x, "x");
        MathGuards.requirePositive(a, "a");
        MathGuards.requirePositive(b, "b");
        if (x == 0.0) {
            return 0.0;
        }
        if (x == 1.0) {
            return 1.0;
        }
        double bt = Math.exp(
                a * Math.log(x) + b * Math.log(1.0 - x) - logBeta(a, b));
        if (x < (a + 1.0) / (a + b + 2.0)) {
            return MathGuards.clamp(bt * betaContinuedFraction(x, a, b) / a, 0.0, 1.0);
        }
        return MathGuards.clamp(1.0 - bt * betaContinuedFraction(1.0 - x, b, a) / b, 0.0, 1.0);
    }

    private static double betaContinuedFraction(double x, double a, double b) {
        double qab = a + b;
        double qap = a + 1.0;
        double qam = a - 1.0;
        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (Math.abs(d) < FPMIN) {
            d = FPMIN;
        }
        d = 1.0 / d;
        double h = d;
        for (int m = 1; m <= MAX_ITER; m++) {
            int m2 = 2 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < FPMIN) {
                d = FPMIN;
            }
            c = 1.0 + aa / c;
            if (Math.abs(c) < FPMIN) {
                c = FPMIN;
            }
            d = 1.0 / d;
            h *= d * c;

            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < FPMIN) {
                d = FPMIN;
            }
            c = 1.0 + aa / c;
            if (Math.abs(c) < FPMIN) {
                c = FPMIN;
            }
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.abs(del - 1.0) < EPS) {
                break;
            }
        }
        return h;
    }

    // ---- Normal ----

    public static double normalPdf(double x, double mu, double sigma) {
        MathGuards.requirePositive(sigma, "sigma");
        return SpecialFunctions.normPdf((x - mu) / sigma) / sigma;
    }

    public static double normalCdf(double x, double mu, double sigma) {
        MathGuards.requirePositive(sigma, "sigma");
        return SpecialFunctions.normCdf((x - mu) / sigma);
    }

    public static double normalInvCdf(double p, double mu, double sigma) {
        MathGuards.requirePositive(sigma, "sigma");
        return mu + sigma * SpecialFunctions.normInv(p);
    }

    // ---- Student-t ----

    public static double studentTPdf(double t, double df) {
        MathGuards.requireFinite(t, "t");
        MathGuards.requirePositive(df, "df");
        double logPdf = logGamma(0.5 * (df + 1.0))
                - logGamma(0.5 * df)
                - 0.5 * Math.log(df * Math.PI)
                - 0.5 * (df + 1.0) * Math.log1p((t * t) / df);
        return Math.exp(logPdf);
    }

    public static double studentTCdf(double t, double df) {
        MathGuards.requireFinite(t, "t");
        MathGuards.requirePositive(df, "df");
        double x = df / (df + t * t);
        double ib = 0.5 * regularizedBeta(x, 0.5 * df, 0.5);
        return t >= 0.0 ? 1.0 - ib : ib;
    }

    public static double studentTInvCdf(double p, double df) {
        MathGuards.requireOpenInterval(p, 0.0, 1.0, "p");
        MathGuards.requirePositive(df, "df");
        if (Math.abs(p - 0.5) < 1e-15) {
            return 0.0;
        }
        boolean neg = p < 0.5;
        double target = neg ? 1.0 - p : p;
        double lo = 0.0;
        double hi = 1.0;
        while (studentTCdf(hi, df) < target && hi < 1e8) {
            hi *= 2.0;
        }
        for (int i = 0; i < 120; i++) {
            double mid = 0.5 * (lo + hi);
            if (studentTCdf(mid, df) < target) {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo < 1e-12 * (1.0 + mid)) {
                break;
            }
        }
        double res = 0.5 * (lo + hi);
        return neg ? -res : res;
    }

    // ---- Chi-Squared ----

    public static double chiSquaredPdf(double x, double df) {
        MathGuards.requireNonNegative(x, "x");
        MathGuards.requirePositive(df, "df");
        if (x == 0.0) {
            if (df < 2.0) {
                return Double.POSITIVE_INFINITY;
            }
            return df == 2.0 ? 0.5 : 0.0;
        }
        double halfDf = 0.5 * df;
        double logPdf = (halfDf - 1.0) * Math.log(x) - 0.5 * x - halfDf * Math.log(2.0) - logGamma(halfDf);
        return Math.exp(logPdf);
    }

    public static double chiSquaredCdf(double x, double df) {
        MathGuards.requireNonNegative(x, "x");
        MathGuards.requirePositive(df, "df");
        return regularizedGammaP(0.5 * df, 0.5 * x);
    }

    public static double chiSquaredInvCdf(double p, double df) {
        MathGuards.requireOpenInterval(p, 0.0, 1.0, "p");
        MathGuards.requirePositive(df, "df");
        double lo = 0.0;
        double hi = Math.max(df, 4.0);
        while (chiSquaredCdf(hi, df) < p && hi < 1e9) {
            hi *= 2.0;
        }
        for (int i = 0; i < 120; i++) {
            double mid = 0.5 * (lo + hi);
            if (chiSquaredCdf(mid, df) < p) {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo < 1e-12 * (1.0 + mid)) {
                break;
            }
        }
        return 0.5 * (lo + hi);
    }

    // ---- F Distribution ----

    public static double fCdf(double x, double df1, double df2) {
        MathGuards.requireNonNegative(x, "x");
        MathGuards.requirePositive(df1, "df1");
        MathGuards.requirePositive(df2, "df2");
        if (x == 0.0) {
            return 0.0;
        }
        double num = df1 * x;
        double arg = num / (num + df2);
        return regularizedBeta(arg, 0.5 * df1, 0.5 * df2);
    }

    // ---- Beta Distribution ----

    public static double betaPdf(double x, double a, double b) {
        MathGuards.requireProbability(x, "x");
        MathGuards.requirePositive(a, "a");
        MathGuards.requirePositive(b, "b");
        if (x == 0.0) {
            return a < 1.0 ? Double.POSITIVE_INFINITY : (a == 1.0 ? b : 0.0);
        }
        if (x == 1.0) {
            return b < 1.0 ? Double.POSITIVE_INFINITY : (b == 1.0 ? a : 0.0);
        }
        double logPdf = (a - 1.0) * Math.log(x) + (b - 1.0) * Math.log(1.0 - x) - logBeta(a, b);
        return Math.exp(logPdf);
    }

    public static double betaCdf(double x, double a, double b) {
        return regularizedBeta(x, a, b);
    }

    public static double betaInvCdf(double p, double a, double b) {
        MathGuards.requireOpenInterval(p, 0.0, 1.0, "p");
        MathGuards.requirePositive(a, "a");
        MathGuards.requirePositive(b, "b");
        double lo = 0.0;
        double hi = 1.0;
        for (int i = 0; i < 120; i++) {
            double mid = 0.5 * (lo + hi);
            if (betaCdf(mid, a, b) < p) {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo < 1e-12) {
                break;
            }
        }
        return 0.5 * (lo + hi);
    }

    public static double betaMean(double a, double b) {
        MathGuards.requirePositive(a, "a");
        MathGuards.requirePositive(b, "b");
        return a / (a + b);
    }

    public static double betaVariance(double a, double b) {
        MathGuards.requirePositive(a, "a");
        MathGuards.requirePositive(b, "b");
        double s = a + b;
        return (a * b) / (s * s * (s + 1.0));
    }

    // ---- Binomial & Poisson ----

    public static double binomialPmf(int k, int n, double p) {
        MathGuards.requireProbability(p, "p");
        if (n < 0 || k < 0 || k > n) {
            return 0.0;
        }
        if (p == 0.0) {
            return k == 0 ? 1.0 : 0.0;
        }
        if (p == 1.0) {
            return k == n ? 1.0 : 0.0;
        }
        double logPmf = logFactorial(n) - logFactorial(k) - logFactorial(n - k)
                + k * Math.log(p) + (n - k) * Math.log(1.0 - p);
        return Math.exp(logPmf);
    }

    public static double binomialCdf(int k, int n, double p) {
        MathGuards.requireProbability(p, "p");
        if (n < 0) {
            throw new IllegalArgumentException("n must be >= 0");
        }
        if (k < 0) {
            return 0.0;
        }
        if (k >= n) {
            return 1.0;
        }
        return regularizedBeta(1.0 - p, n - k, k + 1.0);
    }

    public static double poissonPmf(int k, double lambda) {
        MathGuards.requireNonNegative(lambda, "lambda");
        if (k < 0) {
            return 0.0;
        }
        if (lambda == 0.0) {
            return k == 0 ? 1.0 : 0.0;
        }
        double logPmf = k * Math.log(lambda) - lambda - logFactorial(k);
        return Math.exp(logPmf);
    }

    public static double poissonCdf(int k, double lambda) {
        MathGuards.requireNonNegative(lambda, "lambda");
        if (k < 0) {
            return 0.0;
        }
        return regularizedGammaQ(k + 1.0, lambda);
    }

    /**
     * Exact Clopper-Pearson confidence interval for a binomial proportion.
     */
    public static double[] clopperPearsonCi(int successes, int trials, double alpha) {
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        if (trials <= 0 || successes < 0 || successes > trials) {
            throw new IllegalArgumentException("Invalid successes/trials: " + successes + "/" + trials);
        }
        double lo = successes == 0
                ? 0.0
                : betaInvCdf(0.5 * alpha, successes, trials - successes + 1.0);
        double hi = successes == trials
                ? 1.0
                : betaInvCdf(1.0 - 0.5 * alpha, successes + 1.0, trials - successes);
        return new double[]{lo, hi};
    }

    /**
     * Wilson score confidence interval for a binomial proportion.
     */
    public static double[] wilsonScoreCi(int successes, int trials, double alpha) {
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        if (trials <= 0 || successes < 0 || successes > trials) {
            throw new IllegalArgumentException("Invalid successes/trials: " + successes + "/" + trials);
        }
        double z = SpecialFunctions.normInv(1.0 - 0.5 * alpha);
        double z2 = z * z;
        double phat = (double) successes / trials;
        double denom = 1.0 + z2 / trials;
        double center = (phat + z2 / (2.0 * trials)) / denom;
        double half = (z / denom) * Math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * trials)) / trials);
        return new double[]{Math.max(0.0, center - half), Math.min(1.0, center + half)};
    }
}
