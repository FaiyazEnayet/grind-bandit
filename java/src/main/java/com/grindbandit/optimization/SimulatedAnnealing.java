package com.grindbandit.optimization;

import java.util.Random;
import java.util.function.ToDoubleFunction;

/**
 * Simulated Annealing global optimizer for bounded continuous black-box
 * objectives with geometric cooling schedules.
 */
public final class SimulatedAnnealing {

    public static final class AnnealingResult {
        public final double[] bestParams;
        public final double bestValue;
        public final int evaluations;

        public AnnealingResult(double[] bestParams, double bestValue, int evaluations) {
            this.bestParams = bestParams.clone();
            this.bestValue = bestValue;
            this.evaluations = evaluations;
        }
    }

    private SimulatedAnnealing() {}

    public static AnnealingResult minimize(
            ToDoubleFunction<double[]> objective,
            double[] lowerBounds,
            double[] upperBounds,
            int maxSteps,
            double initialTemp,
            double coolingRate,
            long seed) {
        int dim = lowerBounds.length;
        Random rng = new Random(seed);
        double[] current = new double[dim];
        for (int i = 0; i < dim; i++) {
            current[i] = lowerBounds[i] + rng.nextDouble() * (upperBounds[i] - lowerBounds[i]);
        }
        double currentVal = objective.applyAsDouble(current);
        double[] best = current.clone();
        double bestVal = currentVal;
        double temp = initialTemp;

        for (int step = 0; step < maxSteps; step++) {
            double[] candidate = current.clone();
            double stepScale = Math.max(0.01, temp / Math.max(1e-9, initialTemp));
            for (int i = 0; i < dim; i++) {
                double span = upperBounds[i] - lowerBounds[i];
                candidate[i] += rng.nextGaussian() * span * 0.15 * stepScale;
                candidate[i] = Math.max(lowerBounds[i], Math.min(upperBounds[i], candidate[i]));
            }
            double candVal = objective.applyAsDouble(candidate);
            double delta = candVal - currentVal;
            if (delta < 0.0 || rng.nextDouble() < Math.exp(-delta / Math.max(1e-12, temp))) {
                current = candidate;
                currentVal = candVal;
                if (candVal < bestVal) {
                    best = candidate.clone();
                    bestVal = candVal;
                }
            }
            temp *= coolingRate;
        }
        return new AnnealingResult(best, bestVal, maxSteps + 1);
    }
}
