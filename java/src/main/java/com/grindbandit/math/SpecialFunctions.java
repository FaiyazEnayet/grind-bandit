package com.grindbandit.math;

/**
 * Special mathematical functions used across Thompson sampling, calibration,
 * and off-policy evaluation: error function (matching IEEE/libm precision),
 * standard normal CDF/PDF/inverse CDF, numerically stable softmax, and
 * log-sum-exp.
 */
public final class SpecialFunctions {

    public static final double SQRT_2 = Math.sqrt(2.0);
    public static final double INV_SQRT_2PI = 1.0 / Math.sqrt(2.0 * Math.PI);
    public static final double CI_95_Z = 1.959963984540054;
    public static final double LOG_2 = Math.log(2.0);

    private SpecialFunctions() {
    }

    /**
     * Computes erf(x) to roughly full double precision (~1e-15 relative error)
     * using rational Chebyshev approximations for three regions:
     * |x| &lt;= 0.46875, 0.46875 &lt; |x| &lt;= 4.0, and |x| &gt; 4.0.
     *
     * <p>Follows the classic Cody (1969) rational approximation used in cephes
     * and standard math libraries so analytic selection probabilities match
     * Python's {@code math.erf} within {@code 1e-14}.
     */
    public static double erf(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        if (x == 0.0) {
            return x;
        }
        double ax = Math.abs(x);
        if (ax >= 6.0) {
            return x > 0.0 ? 1.0 : -1.0;
        }
        double result;
        if (ax <= 0.46875) {
            result = erfSmall(ax);
        } else {
            result = 1.0 - erfcPositive(ax);
        }
        return x < 0.0 ? -result : result;
    }

    public static double erfc(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        if (x == 0.0) {
            return 1.0;
        }
        double ax = Math.abs(x);
        if (ax >= 27.0) {
            return x > 0.0 ? 0.0 : 2.0;
        }
        if (x < 0.0) {
            return 1.0 + (ax <= 0.46875 ? erfSmall(ax) : 1.0 - erfcPositive(ax));
        }
        return ax <= 0.46875 ? 1.0 - erfSmall(ax) : erfcPositive(ax);
    }

    private static double erfSmall(double x) {
        double[] a = {
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-01
        };
        double[] b = {
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03
        };
        double ysq = x * x;
        double xnum = a[4] * ysq;
        double xden = ysq;
        for (int i = 0; i < 3; i++) {
            xnum = (xnum + a[i]) * ysq;
            xden = (xden + b[i]) * ysq;
        }
        return x * (xnum + a[3]) / (xden + b[3]);
    }

    private static double erfcPositive(double x) {
        double ysq = x * x;
        double result;
        if (x <= 4.0) {
            double[] c = {
                5.64188496988670089e-01,
                8.88314979438837594e00,
                6.61191906371416295e01,
                2.98635138197400131e02,
                8.81952221241769090e02,
                1.71204761263407058e03,
                2.05107837782607147e03,
                1.23033935479799725e03,
                2.15311535474403846e-08
            };
            double[] d = {
                1.57449261107098347e01,
                1.17693950891312499e02,
                5.37181101862009858e02,
                1.62138957456669019e03,
                3.29079923573345963e03,
                4.36261909014324716e03,
                3.43936767414372164e03,
                1.23033935480374942e03
            };
            double xnum = c[8] * x;
            double xden = x;
            for (int i = 0; i < 7; i++) {
                xnum = (xnum + c[i]) * x;
                xden = (xden + d[i]) * x;
            }
            result = (xnum + c[7]) / (xden + d[7]);
        } else {
            double[] p = {
                3.05326634961232344e-01,
                3.60344899949804439e-01,
                1.25781726111229246e-01,
                1.60837851487422766e-02,
                6.58749161529837803e-04,
                1.63153871373020978e-02
            };
            double[] q = {
                2.56852019228982242e00,
                1.87295284992346047e00,
                5.27905102951428412e-01,
                6.05183413124413191e-02,
                2.33520497626869185e-03
            };
            double y = 1.0 / ysq;
            double xnum = p[5] * y;
            double xden = y;
            for (int i = 0; i < 4; i++) {
                xnum = (xnum + p[i]) * y;
                xden = (xden + q[i]) * y;
            }
            result = y * (xnum + p[4]) / (xden + q[4]);
            result = (INV_SQRT_2PI * Math.sqrt(2.0) - result) / x;
        }
        double xsq = Math.floor(x * 16.0) / 16.0;
        double del = (x - xsq) * (x + xsq);
        return Math.exp(-xsq * xsq) * Math.exp(-del) * result;
    }

    public static double normCdf(double z) {
        if (Double.isNaN(z)) {
            return Double.NaN;
        }
        return 0.5 * (1.0 + erf(z / SQRT_2));
    }

    public static double normPdf(double z) {
        return INV_SQRT_2PI * Math.exp(-0.5 * z * z);
    }

    /**
     * Acklam's rational approximation for the standard normal inverse CDF.
     */
    public static double normInv(double p) {
        MathGuards.requireOpenInterval(p, 0.0, 1.0, "p");
        double[] a = {
            -3.969683028665376e+01,
             2.209460984245205e+02,
            -2.759285104469687e+02,
             1.383577518672690e+02,
            -3.066479806614716e+01,
             2.506628277459239e+00
        };
        double[] b = {
            -5.447609879822406e+01,
             1.615858368580409e+02,
            -1.556989798598866e+02,
             6.680131188771972e+01,
            -1.328068155288572e+01
        };
        double[] c = {
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e+00,
            -2.549732539343734e+00,
             4.374664141464968e+00,
             2.938163982698783e+00
        };
        double[] d = {
             7.784695709041462e-03,
             3.224671290700398e-01,
             2.445134137142996e+00,
             3.754408661907416e+00
        };
        double pLow = 0.02425;
        double pHigh = 1.0 - pLow;
        if (p < pLow) {
            double q = Math.sqrt(-2.0 * Math.log(p));
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                    / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
        } else if (p <= pHigh) {
            double q = p - 0.5;
            double r = q * q;
            return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
                    / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
        } else {
            double q = Math.sqrt(-2.0 * Math.log(1.0 - p));
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                    / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
        }
    }

    public static double sigmoid(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        if (x >= 0.0) {
            double e = Math.exp(-x);
            return 1.0 / (1.0 + e);
        }
        double e = Math.exp(x);
        return e / (1.0 + e);
    }

    public static double logit(double p) {
        MathGuards.requireOpenInterval(p, 0.0, 1.0, "p");
        return Math.log(p / (1.0 - p));
    }

    public static double logSumExp(double[] values) {
        MathGuards.requireFiniteVector(values, "values");
        double max = values[0];
        for (int i = 1; i < values.length; i++) {
            if (values[i] > max) {
                max = values[i];
            }
        }
        double sum = 0.0;
        for (double v : values) {
            sum += Math.exp(v - max);
        }
        return max + Math.log(sum);
    }

    public static double[] softmax(double[] logits) {
        MathGuards.requireFiniteVector(logits, "logits");
        double max = logits[0];
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > max) {
                max = logits[i];
            }
        }
        double[] out = new double[logits.length];
        double sum = 0.0;
        for (int i = 0; i < logits.length; i++) {
            double e = Math.exp(logits[i] - max);
            out[i] = e;
            sum += e;
        }
        if (!Double.isFinite(sum) || sum <= 0.0) {
            throw new IllegalArgumentException("softmax overflowed to non-finite normalizer");
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= sum;
        }
        return out;
    }

    public static double[] softmax(double[] scores, double temperature) {
        MathGuards.requirePositive(temperature, "temperature");
        MathGuards.requireFiniteVector(scores, "scores");
        double[] scaled = new double[scores.length];
        for (int i = 0; i < scores.length; i++) {
            scaled[i] = MathGuards.requireFinite(scores[i] / temperature, "scaled[" + i + "]");
        }
        return softmax(scaled);
    }

    public static double binaryCrossEntropy(double p, double y, double eps) {
        MathGuards.requireProbability(p, "p");
        MathGuards.requireBinaryOutcome(y, "y");
        MathGuards.requireOpenInterval(eps, 0.0, 0.5, "eps");
        double pc = MathGuards.clamp(p, eps, 1.0 - eps);
        return -(y * Math.log(pc) + (1.0 - y) * Math.log(1.0 - pc));
    }
}
