package com.grindbandit.optim;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * Differentiable scalar objective contract plus central-difference numerical
 * gradient verification for optimization unit testing.
 */
@FunctionalInterface
public interface ObjectiveFunction {

    record ValueAndGrad(double value, double[] gradient) {
        public ValueAndGrad {
            MathGuards.requireFinite(value, "value");
            MathGuards.requireFiniteVector(gradient, "gradient");
        }
    }

    ValueAndGrad evaluate(double[] x);

    /**
     * Computes central finite-difference gradient approximation.
     */
    static double[] numericalGradient(ObjectiveFunction fn, double[] x, double h) {
        MathGuards.requirePositive(h, "h");
        double[] grad = new double[x.length];
        double[] probe = VectorOps.copy(x);
        for (int i = 0; i < x.length; i++) {
            double orig = probe[i];
            probe[i] = orig + h;
            double fPlus = fn.evaluate(probe).value();
            probe[i] = orig - h;
            double fMinus = fn.evaluate(probe).value();
            probe[i] = orig;
            grad[i] = (fPlus - fMinus) / (2.0 * h);
        }
        return grad;
    }

    /**
     * Returns maximum relative error between analytic and numerical gradients.
     */
    static double maxRelativeGradientError(ObjectiveFunction fn, double[] x, double h) {
        double[] analytic = fn.evaluate(x).gradient();
        double[] numeric = numericalGradient(fn, x, h);
        double maxRel = 0.0;
        for (int i = 0; i < x.length; i++) {
            double num = Math.abs(analytic[i] - numeric[i]);
            double den = Math.max(1e-8, Math.max(Math.abs(analytic[i]), Math.abs(numeric[i])));
            maxRel = Math.max(maxRel, num / den);
        }
        return maxRel;
    }
}
