package com.grindbandit.optimization;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.Arrays;

/**
 * Exact Euclidean projections onto the probability simplex, L1 ball, L2 ball,
 * and box constraints for constrained bandit and policy optimization.
 */
public final class SimplexProjection {

    private SimplexProjection() {
    }

    /**
     * Duchi et al. (2008) exact O(d log d) Euclidean projection onto
     * {w >= 0 : sum(w) = radius}.
     */
    public static double[] projectSimplex(double[] v, double radius) {
        MathGuards.requireNonEmpty(v, "v");
        MathGuards.requirePositive(radius, "radius");
        int n = v.length;
        double[] u = v.clone();
        Arrays.sort(u);
        for (int l = 0, r = n - 1; l < r; l++, r--) {
            double t = u[l];
            u[l] = u[r];
            u[r] = t;
        }
        double cssv = 0.0;
        int rho = 0;
        for (int i = 0; i < n; i++) {
            cssv += u[i];
            double cond = u[i] - (cssv - radius) / (i + 1);
            if (cond > 0.0) {
                rho = i;
            }
        }
        double sum = 0.0;
        for (int i = 0; i <= rho; i++) {
            sum += u[i];
        }
        double theta = (sum - radius) / (rho + 1);
        double[] w = new double[n];
        for (int i = 0; i < n; i++) {
            w[i] = Math.max(0.0, v[i] - theta);
        }
        return w;
    }

    public static double[] projectProbabilitySimplex(double[] v) {
        return projectSimplex(v, 1.0);
    }

    public static double[] projectL1Ball(double[] v, double radius) {
        MathGuards.requireNonEmpty(v, "v");
        MathGuards.requirePositive(radius, "radius");
        if (VectorOps.norm1(v) <= radius) {
            return v.clone();
        }
        double[] abs = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            abs[i] = Math.abs(v[i]);
        }
        double[] proj = projectSimplex(abs, radius);
        double[] out = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            out[i] = Math.copySign(proj[i], v[i]);
        }
        return out;
    }

    public static double[] projectL2Ball(double[] v, double radius) {
        MathGuards.requireNonEmpty(v, "v");
        MathGuards.requirePositive(radius, "radius");
        double norm = VectorOps.norm2(v);
        if (norm <= radius) {
            return v.clone();
        }
        return VectorOps.scale(v, radius / norm);
    }

    public static double[] projectBox(double[] v, double lo, double hi) {
        MathGuards.requireNonEmpty(v, "v");
        if (lo > hi) {
            throw new IllegalArgumentException("lo > hi");
        }
        return VectorOps.elementwiseClamp(v, lo, hi);
    }
}
