package com.grindbandit.algebra;

/**
 * Univariate real polynomial supporting Horner evaluation, symbolic
 * differentiation, integration, addition, and multiplication.
 */
public final class Polynomial {

    private final double[] coeffs; // c[0] + c[1]x + c[2]x^2 + ...

    public Polynomial(double... coeffs) {
        this.coeffs = coeffs.length == 0 ? new double[]{0.0} : coeffs.clone();
    }

    public int degree() {
        for (int i = coeffs.length - 1; i >= 0; i--) {
            if (Math.abs(coeffs[i]) > 1e-15) return i;
        }
        return 0;
    }

    public double evaluate(double x) {
        double acc = 0.0;
        for (int i = coeffs.length - 1; i >= 0; i--) {
            acc = acc * x + coeffs[i];
        }
        return acc;
    }

    public Polynomial derivative() {
        if (coeffs.length <= 1) return new Polynomial(0.0);
        double[] d = new double[coeffs.length - 1];
        for (int i = 1; i < coeffs.length; i++) d[i - 1] = i * coeffs[i];
        return new Polynomial(d);
    }

    public Polynomial integrate(double constant) {
        double[] out = new double[coeffs.length + 1];
        out[0] = constant;
        for (int i = 0; i < coeffs.length; i++) out[i + 1] = coeffs[i] / (i + 1.0);
        return new Polynomial(out);
    }

    public Polynomial add(Polynomial other) {
        int len = Math.max(this.coeffs.length, other.coeffs.length);
        double[] out = new double[len];
        for (int i = 0; i < len; i++) {
            double a = i < this.coeffs.length ? this.coeffs[i] : 0.0;
            double b = i < other.coeffs.length ? other.coeffs[i] : 0.0;
            out[i] = a + b;
        }
        return new Polynomial(out);
    }

    public Polynomial multiply(Polynomial other) {
        double[] out = new double[this.coeffs.length + other.coeffs.length - 1];
        for (int i = 0; i < this.coeffs.length; i++) {
            for (int j = 0; j < other.coeffs.length; j++) {
                out[i + j] += this.coeffs[i] * other.coeffs[j];
            }
        }
        return new Polynomial(out);
    }

    public double[] coefficients() {
        return coeffs.clone();
    }
}
