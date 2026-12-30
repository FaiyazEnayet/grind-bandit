package com.grindbandit.optim;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Deque;
import java.util.List;

/**
 * Two-loop Limited-Memory BFGS (L-BFGS) quasi-Newton optimizer with Armijo
 * backtracking line search for smooth convex and mildly non-convex objectives.
 */
public final class LbfgsOptimizer {

    public record Result(
            double[] solution,
            double value,
            double finalGradNorm,
            int iterations,
            boolean converged,
            List<Double> valueHistory) {
    }

    private record CurvaturePair(double[] s, double[] y, double rho) {
    }

    private LbfgsOptimizer() {
    }

    public static Result minimize(
            ObjectiveFunction fn,
            double[] initial,
            int historySize,
            int maxIterations,
            double gradTolerance) {
        MathGuards.requireNonNull(fn, "fn");
        MathGuards.requireFiniteVector(initial, "initial");
        MathGuards.requirePositiveInt(historySize, "historySize");
        MathGuards.requirePositiveInt(maxIterations, "maxIterations");
        MathGuards.requirePositive(gradTolerance, "gradTolerance");

        int d = initial.length;
        double[] x = Arrays.copyOf(initial, d);
        ObjectiveFunction.ValueAndGrad cur = fn.evaluate(x);
        Deque<CurvaturePair> history = new ArrayDeque<>(historySize);
        List<Double> values = new ArrayList<>(maxIterations);
        values.add(cur.value());

        int iter = 0;
        boolean converged = false;
        double gradNorm = VectorOps.norm2(cur.gradient());

        for (; iter < maxIterations; iter++) {
            gradNorm = VectorOps.norm2(cur.gradient());
            if (gradNorm <= gradTolerance) {
                converged = true;
                break;
            }
            double[] dir = computeDirection(cur.gradient(), history);
            // Safeguard: ensure descent direction.
            if (VectorOps.dot(dir, cur.gradient()) >= 0.0) {
                history.clear();
                dir = VectorOps.scale(cur.gradient(), -1.0);
            }

            double step = armijoLineSearch(fn, x, cur, dir, 1.0, 1e-4, 0.5, 25);
            double[] xNext = VectorOps.axpy(step, dir, x);
            ObjectiveFunction.ValueAndGrad next = fn.evaluate(xNext);

            double[] s = VectorOps.sub(xNext, x);
            double[] y = VectorOps.sub(next.gradient(), cur.gradient());
            double sy = VectorOps.dot(s, y);
            if (sy > 1e-12) {
                if (history.size() == historySize) {
                    history.removeFirst();
                }
                history.addLast(new CurvaturePair(s, y, 1.0 / sy));
            }
            x = xNext;
            cur = next;
            values.add(cur.value());
        }
        return new Result(x, cur.value(), gradNorm, iter, converged, values);
    }

    private static double[] computeDirection(double[] grad, Deque<CurvaturePair> history) {
        double[] q = VectorOps.copy(grad);
        if (history.isEmpty()) {
            return VectorOps.scale(q, -1.0);
        }
        List<CurvaturePair> pairs = new ArrayList<>(history);
        int m = pairs.size();
        double[] alpha = new double[m];

        for (int i = m - 1; i >= 0; i--) {
            CurvaturePair p = pairs.get(i);
            alpha[i] = p.rho() * VectorOps.dot(p.s(), q);
            VectorOps.axpyInPlace(q, -alpha[i], p.y());
        }

        CurvaturePair last = pairs.get(m - 1);
        double yy = VectorOps.dot(last.y(), last.y());
        double gamma = yy > 1e-12 ? VectorOps.dot(last.s(), last.y()) / yy : 1.0;
        double[] r = VectorOps.scale(q, gamma);

        for (int i = 0; i < m; i++) {
            CurvaturePair p = pairs.get(i);
            double beta = p.rho() * VectorOps.dot(p.y(), r);
            VectorOps.axpyInPlace(r, alpha[i] - beta, p.s());
        }
        return VectorOps.scale(r, -1.0);
    }

    private static double armijoLineSearch(
            ObjectiveFunction fn,
            double[] x,
            ObjectiveFunction.ValueAndGrad cur,
            double[] dir,
            double initStep,
            double c1,
            double shrink,
            int maxBacktracks) {
        double step = initStep;
        double directionalDeriv = VectorOps.dot(cur.gradient(), dir);
        for (int k = 0; k < maxBacktracks; k++) {
            double[] candidate = VectorOps.axpy(step, dir, x);
            double fCand = fn.evaluate(candidate).value();
            if (fCand <= cur.value() + c1 * step * directionalDeriv) {
                return step;
            }
            step *= shrink;
        }
        return step;
    }
}
