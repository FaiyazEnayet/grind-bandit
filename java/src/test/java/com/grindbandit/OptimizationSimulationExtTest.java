package com.grindbandit;

import com.grindbandit.optimization.CoordinateDescent;
import com.grindbandit.optimization.EvolutionaryOptimizer;
import com.grindbandit.optimization.SimplexLpSolver;
import com.grindbandit.optimization.SimulatedAnnealing;
import com.grindbandit.simulation.CohortSimulator;
import com.grindbandit.simulation.DifficultyCalibrationSim;
import com.grindbandit.simulation.RewardNoiseModels;
import com.grindbandit.simulation.SimulationReportFormatter;

import java.util.List;
import java.util.Random;

/**
 * Unit tests for extended optimization and simulation modules.
 */
public final class OptimizationSimulationExtTest {

    public static void runAll() {
        testSimulatedAnnealing();
        testCoordinateDescent();
        testEvolutionaryOptimizer();
        testSimplexLpSolver();
        testSimulationExtensions();
    }

    private static void testSimulatedAnnealing() {
        SimulatedAnnealing.AnnealingResult res = SimulatedAnnealing.minimize(
                p -> (p[0] - 2.0) * (p[0] - 2.0) + (p[1] + 1.0) * (p[1] + 1.0),
                new double[]{-5.0, -5.0},
                new double[]{5.0, 5.0},
                1500,
                5.0,
                0.995,
                42L);
        TestAssert.assertTrue(res.bestValue < 0.1, "SA finds near-optimal quadratic minimum");
    }

    private static void testCoordinateDescent() {
        CoordinateDescent.Result res = CoordinateDescent.minimize(
                p -> (p[0] - 1.5) * (p[0] - 1.5) + (p[1] - 0.5) * (p[1] - 0.5),
                new double[]{0.0, 0.0},
                new double[]{-3.0, -3.0},
                new double[]{3.0, 3.0},
                0.2,
                1e-4,
                200);
        TestAssert.assertNear(1.5, res.params[0], 0.02, "CD x0");
        TestAssert.assertNear(0.5, res.params[1], 0.02, "CD x1");
    }

    private static void testEvolutionaryOptimizer() {
        EvolutionaryOptimizer.OptResult res = EvolutionaryOptimizer.minimize(
                p -> p[0] * p[0] + p[1] * p[1],
                new double[]{-4.0, -4.0},
                new double[]{4.0, 4.0},
                24,
                6,
                60,
                0.2,
                17L);
        TestAssert.assertTrue(res.bestValue < 0.05, "ES converges near origin");
    }

    private static void testSimplexLpSolver() {
        // Maximize 3x + 2y s.t. x + y <= 4, x <= 2, y <= 3, x,y >= 0 -> optimal (2, 2), obj 10
        SimplexLpSolver.LpSolution sol = SimplexLpSolver.maximize(
                new double[][]{{1.0, 1.0}, {1.0, 0.0}, {0.0, 1.0}},
                new double[]{4.0, 2.0, 3.0},
                new double[]{3.0, 2.0},
                50);
        TestAssert.assertTrue(sol.optimal, "LP finds optimal solution");
        TestAssert.assertNear(10.0, sol.objectiveValue, 1e-9, "LP optimal objective = 10");
        TestAssert.assertNear(2.0, sol.primal[0], 1e-9, "LP x = 2");
        TestAssert.assertNear(2.0, sol.primal[1], 1e-9, "LP y = 2");
    }

    private static void testSimulationExtensions() {
        CohortSimulator.LearnerProfile[] cohort = CohortSimulator.generateCohort(50, 99L);
        TestAssert.assertEquals(50, cohort.length, "Cohort size");
        double r0 = CohortSimulator.simulateRetentionProbability(cohort[0], 0, true);
        double r4 = CohortSimulator.simulateRetentionProbability(cohort[0], 4, false);
        TestAssert.assertTrue(r0 >= 0.0 && r0 <= 1.0 && r4 >= 0.0 && r4 <= 1.0, "Valid retention probs");

        Random rng = new Random(12L);
        double g = RewardNoiseModels.gaussian(1.0, 0.5, rng);
        double t = RewardNoiseModels.heavyTailed(0.0, 1.0, 5, rng);
        double b = RewardNoiseModels.bernoulli(0.5, rng);
        TestAssert.assertTrue(Double.isFinite(g) && Double.isFinite(t) && (b == 0.0 || b == 1.0),
                "Noise generators produce valid values");

        double p2 = DifficultyCalibrationSim.probabilityCorrect2Pl(0.0, 0.0, 1.0);
        TestAssert.assertNear(0.5, p2, 1e-12, "2PL at ability == difficulty = 0.5");
        String csv = SimulationReportFormatter.toCsv(List.of(
                new SimulationReportFormatter.PolicySnapshot("ucb1", 0.7, 12.3, 0.85, 4.2)));
        TestAssert.assertTrue(csv.contains("ucb1"), "CSV includes policy name");
    }
}
