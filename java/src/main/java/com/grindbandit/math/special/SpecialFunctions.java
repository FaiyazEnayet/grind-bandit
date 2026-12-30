package com.grindbandit.math.special;

/**
 * Special mathematical functions required for statistical tests and Bayesian
 * bandit posteriors: log-gamma, beta, error function, and incomplete gamma.
 */
public final class SpecialFunctions {

    private static final double[] LANCZOS = {
            676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012,
            9.9843695780195716e-6, 1.5056327351493116e-7
    };

    private SpecialFunctions() {}

    public static double logGamma(double x) {
        if (x < 0.5) {
            return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1.0 - x);
        }
        double z = x - 1.0;
        double a = 0.99999999999980993;
        for (int i = 0; i < LANCZOS.length; i++) {
            a += LANCZOS[i] / (z + i + 1.0);
        }
        double t = z + LANCZOS.length - 0.5;
        return 0.5 * Math.log(2.0 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
    }

    public static double logBeta(double a, double b) {
        return logGamma(a) + logGamma(b) - logGamma(a + b);
    }

    public static double erf(double x) {
        return 1.0 - erfc(x);
    }

    public static double erfc(double x) {
        double z = Math.abs(x);
        double t = 1.0 / (1.0 + 0.5 * z);
        double ans = t * Math.exp(-z * z - 1.26551223
                + t * (1.00002368
                + t * (0.37409196
                + t * (0.09678418
                + t * (-0.18628806
                + t * (0.27886807
                + t * (-1.13520398
                + t * (1.48851587
                + t * (-0.82215223
                + t * 0.17087277)))))))));
        return x >= 0.0 ? ans : 2.0 - ans;
    }

    public static double normalCdf(double x) {
        return 0.5 * erfc(-x / Math.sqrt(2.0));
    }

    public static double regularizedGammaP(double a, double x) {
        if (x < 0.0 || a <= 0.0) {
            throw new IllegalArgumentException("Invalid arguments for regularizedGammaP");
        }
        if (x == 0.0) return 0.0;
        double sum = 1.0 / a;
        double term = sum;
        for (int n = 1; n < 200; n++) {
            term *= x / (a + n);
            sum += term;
            if (Math.abs(term) < 1e-14 * Math.abs(sum)) {
                break;
            }
        }
        return sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
    }

    public static double digamma(double x) {
        double result = 0.0;
        double v = x;
        while (v < 6.0) {
            result -= 1.0 / v;
            v += 1.0;
        }
        double inv = 1.0 / v;
        double inv2 = inv * inv;
        result += Math.log(v) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0));
        return result;
    }

    /**
     * Regularized incomplete beta function I_x(a, b) using Lentz continued fraction.
     */
    public static double regularizedIncompleteBeta(double a, double b, double x) {
        if (x <= 0.0) return 0.0;
        if (x >= 1.0) return 1.0;
        if (x > (a + 1.0) / (a + b + 2.0)) {
            return 1.0 - regularizedIncompleteBeta(b, a, 1.0 - x);
        }
        double logFront = Math.log(x) * a + Math.log(1.0 - x) * b - logBeta(a, b);
        double front = Math.exp(logFront) / a;
        double fpMin = 1e-30;
        double c = 1.0;
        double d = 1.0 - (a + b) * x / (a + 1.0);
        if (Math.abs(d) < fpMin) d = fpMin;
        d = 1.0 / d;
        double h = d;
        for (int m = 1; m <= 200; m++) {
            int m2 = 2 * m;
            double aa = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < fpMin) d = fpMin;
            c = 1.0 + aa / c;
            if (Math.abs(c) < fpMin) c = fpMin;
            d = 1.0 / d;
            h *= d * c;

            aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0));
            d = 1.0 + aa * d;
            if (Math.abs(d) < fpMin) d = fpMin;
            c = 1.0 + aa / c;
            if (Math.abs(c) < fpMin) c = fpMin;
            d = 1.0 / d;
            double delta = d * c;
            h *= delta;
            if (Math.abs(delta - 1.0) < 1e-12) break;
        }
        return Math.max(0.0, Math.min(1.0, front * h));
    }
}
