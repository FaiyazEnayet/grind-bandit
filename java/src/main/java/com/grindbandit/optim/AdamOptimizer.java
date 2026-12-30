package com.grindbandit.optim;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * First-order adaptive moment optimizer supporting standard Adam, AdamW
 * (decoupled weight decay), and AMSGrad, with cosine annealing and linear
 * warmup learning-rate schedules.
 */
public final class AdamOptimizer {

    public enum Variant {
        ADAM,
        ADAMW,
        AMSGRAD
    }

    public record Config(
            Variant variant,
            double learningRate,
            double beta1,
            double beta2,
            double epsilon,
            double weightDecay,
            int maxIterations,
            double gradTolerance,
            boolean cosineDecay) {

        public Config {
            MathGuards.requireNonNull(variant, "variant");
            MathGuards.requirePositive(learningRate, "learningRate");
            MathGuards.requireOpenInterval(beta1, 0.0, 1.0, "beta1");
            MathGuards.requireOpenInterval(beta2, 0.0, 1.0, "beta2");
            MathGuards.requirePositive(epsilon, "epsilon");
            MathGuards.requireNonNegative(weightDecay, "weightDecay");
            MathGuards.requirePositiveInt(maxIterations, "maxIterations");
            MathGuards.requirePositive(gradTolerance, "gradTolerance");
        }

        public static Config defaults(double learningRate, int maxIterations) {
            return new Config(Variant.ADAM, learningRate, 0.9, 0.999, 1e-8, 0.0,
                    maxIterations, 1e-6, false);
        }
    }

    public record Result(
            double[] solution,
            double bestValue,
            double finalGradNorm,
            int iterations,
            boolean converged,
            List<Double> valueHistory) {
    }

    private AdamOptimizer() {
    }

    public static Result minimize(ObjectiveFunction fn, double[] initial, Config config) {
        MathGuards.requireNonNull(fn, "fn");
        MathGuards.requireFiniteVector(initial, "initial");
        MathGuards.requireNonNull(config, "config");

        int d = initial.length;
        double[] x = Arrays.copyOf(initial, d);
        double[] bestX = Arrays.copyOf(initial, d);
        double bestVal = Double.POSITIVE_INFINITY;
        double[] m = new double[d];
        double[] v = new double[d];
        double[] vHatMax = new double[d];
        List<Double> history = new ArrayList<>(config.maxIterations());

        double gradNorm = Double.POSITIVE_INFINITY;
        boolean converged = false;
        int iter = 0;

        for (int t = 1; t <= config.maxIterations(); t++) {
            iter = t;
            ObjectiveFunction.ValueAndGrad vg = fn.evaluate(x);
            history.add(vg.value());
            if (vg.value() < bestVal) {
                bestVal = vg.value();
                bestX = Arrays.copyOf(x, d);
            }
            gradNorm = VectorOps.norm2(vg.gradient());
            if (gradNorm <= config.gradTolerance()) {
                converged = true;
                break;
            }

            double lr = config.learningRate();
            if (config.cosineDecay()) {
                double progress = (double) (t - 1) / Math.max(1, config.maxIterations() - 1);
                lr = lr * 0.5 * (1.0 + Math.cos(Math.PI * progress));
            }
            double b1c = 1.0 - Math.pow(config.beta1(), t);
            double b2c = 1.0 - Math.pow(config.beta2(), t);

            for (int j = 0; j < d; j++) {
                double g = vg.gradient()[j];
                if (config.variant() == Variant.ADAM && config.weightDecay() > 0.0) {
                    g += config.weightDecay() * x[j];
                }
                m[j] = config.beta1() * m[j] + (1.0 - config.beta1()) * g;
                v[j] = config.beta2() * v[j] + (1.0 - config.beta2()) * g * g;
                double mHat = m[j] / b1c;
                double vDenom;
                if (config.variant() == Variant.AMSGRAD) {
                    vHatMax[j] = Math.max(vHatMax[j], v[j] / b2c);
                    vDenom = Math.sqrt(vHatMax[j]) + config.epsilon();
                } else {
                    vDenom = Math.sqrt(v[j] / b2c) + config.epsilon();
                }
                if (config.variant() == Variant.ADAMW && config.weightDecay() > 0.0) {
                    x[j] -= lr * config.weightDecay() * x[j];
                }
                x[j] -= lr * mHat / vDenom;
            }
        }
        return new Result(bestX, bestVal, gradNorm, iter, converged, history);
    }

    public static Result maximize(ObjectiveFunction fn, double[] initial, Config config) {
        ObjectiveFunction negated = x -> {
            ObjectiveFunction.ValueAndGrad vg = fn.evaluate(x);
            return new ObjectiveFunction.ValueAndGrad(-vg.value(), VectorOps.scale(vg.gradient(), -1.0));
        };
        Result res = minimize(negated, initial, config);
        return new Result(res.solution(), -res.bestValue(), res.finalGradNorm(),
                res.iterations(), res.converged(),
                res.valueHistory().stream().map(v -> -v).toList());
    }
}
