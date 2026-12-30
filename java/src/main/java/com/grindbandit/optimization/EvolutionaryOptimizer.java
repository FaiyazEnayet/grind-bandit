package com.grindbandit.optimization;

import java.util.Arrays;
import java.util.Comparator;
import java.util.Random;
import java.util.function.ToDoubleFunction;

/**
 * Simple elitist (mu + lambda) evolutionary strategy optimizer for bounded
 * continuous optimization problems.
 */
public final class EvolutionaryOptimizer {

    public static final class OptResult {
        public final double[] bestParams;
        public final double bestValue;
        public final int generations;

        public OptResult(double[] bestParams, double bestValue, int generations) {
            this.bestParams = bestParams.clone();
            this.bestValue = bestValue;
            this.generations = generations;
        }
    }

    private static final class Individual {
        final double[] params;
        double fitness;

        Individual(double[] params, double fitness) {
            this.params = params;
            this.fitness = fitness;
        }
    }

    private EvolutionaryOptimizer() {}

    public static OptResult minimize(
            ToDoubleFunction<double[]> objective,
            double[] lower,
            double[] upper,
            int popSize,
            int eliteCount,
            int generations,
            double mutationScale,
            long seed) {
        int dim = lower.length;
        Random rng = new Random(seed);
        int mu = Math.max(1, Math.min(eliteCount, popSize));

        Individual[] pop = new Individual[popSize];
        for (int i = 0; i < popSize; i++) {
            double[] p = new double[dim];
            for (int d = 0; d < dim; d++) {
                p[d] = lower[d] + rng.nextDouble() * (upper[d] - lower[d]);
            }
            pop[i] = new Individual(p, objective.applyAsDouble(p));
        }
        Arrays.sort(pop, Comparator.comparingDouble(ind -> ind.fitness));

        for (int g = 0; g < generations; g++) {
            double scale = mutationScale * (1.0 - 0.8 * g / Math.max(1, generations));
            for (int i = mu; i < popSize; i++) {
                Individual parentA = pop[rng.nextInt(mu)];
                Individual parentB = pop[rng.nextInt(mu)];
                double[] child = new double[dim];
                for (int d = 0; d < dim; d++) {
                    double blend = 0.5 * (parentA.params[d] + parentB.params[d]);
                    double span = upper[d] - lower[d];
                    double val = blend + rng.nextGaussian() * span * scale;
                    child[d] = Math.max(lower[d], Math.min(upper[d], val));
                }
                pop[i] = new Individual(child, objective.applyAsDouble(child));
            }
            Arrays.sort(pop, Comparator.comparingDouble(ind -> ind.fitness));
        }
        return new OptResult(pop[0].params, pop[0].fitness, generations);
    }
}
