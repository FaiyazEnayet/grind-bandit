package com.grindbandit.optim;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;

/**
 * Preconditioned Conjugate Gradient (PCG) iterative solver for symmetric
 * positive-definite linear systems using a Jacobi diagonal preconditioner.
 */
public final class ConjugateGradientSolver {

    public record SolveResult(double[] solution, double residualNorm, int iterations, boolean converged) {
    }

    private ConjugateGradientSolver() {
    }

    public static SolveResult solve(
            double[][] a,
            double[] b,
            double[] initial,
            double tolerance,
            int maxIterations) {
        MatrixOps.requireSquare(a, "a");
        int n = a.length;
        MathGuards.requireMatchingDimension(b, n, "b");
        MathGuards.requirePositive(tolerance, "tolerance");
        MathGuards.requirePositiveInt(maxIterations, "maxIterations");

        double[] x = initial == null ? VectorOps.zeros(n) : VectorOps.copy(initial);
        double[] r = VectorOps.sub(b, MatrixOps.matVec(a, x));

        double[] invDiag = new double[n];
        for (int i = 0; i < n; i++) {
            invDiag[i] = Math.abs(a[i][i]) > 1e-12 ? 1.0 / a[i][i] : 1.0;
        }
        double[] z = VectorOps.elementwiseMul(invDiag, r);
        double[] p = VectorOps.copy(z);
        double rzOld = VectorOps.dot(r, z);
        double resNorm = VectorOps.norm2(r);

        int iter = 0;
        boolean converged = resNorm <= tolerance;
        while (!converged && iter < maxIterations) {
            double[] ap = MatrixOps.matVec(a, p);
            double pAp = VectorOps.dot(p, ap);
            if (Math.abs(pAp) <= 1e-15) {
                break;
            }
            double alpha = rzOld / pAp;
            VectorOps.axpyInPlace(x, alpha, p);
            VectorOps.axpyInPlace(r, -alpha, ap);
            resNorm = VectorOps.norm2(r);
            iter++;
            if (resNorm <= tolerance) {
                converged = true;
                break;
            }
            z = VectorOps.elementwiseMul(invDiag, r);
            double rzNew = VectorOps.dot(r, z);
            double beta = rzNew / rzOld;
            for (int i = 0; i < n; i++) {
                p[i] = z[i] + beta * p[i];
            }
            rzOld = rzNew;
        }
        return new SolveResult(x, resNorm, iter, converged);
    }

    public static SolveResult solve(double[][] a, double[] b) {
        return solve(a, b, null, 1e-10, Math.max(50, a.length * 4));
    }
}
