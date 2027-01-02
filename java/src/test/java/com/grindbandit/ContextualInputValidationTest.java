package com.grindbandit;

import com.grindbandit.bandits.contextual.ContextualThompsonLinear;
import com.grindbandit.bandits.contextual.DisjointLinUcb;
import com.grindbandit.math.DeterministicRng;

/**
 * Error-path and degenerate-input tests ensuring contextual bandit policies
 * fail fast without corrupting posterior precision or design matrices.
 */
public final class ContextualInputValidationTest {

    private ContextualInputValidationTest() {
    }

    public static void runAll() {
        testThompsonRejectsNonFiniteAndNullInputs();
        testDisjointLinUcbRejectsNonFiniteInputs();
    }

    private static void testThompsonRejectsNonFiniteAndNullInputs() {
        ContextualThompsonLinear ts = new ContextualThompsonLinear(2, 1.0, 0.5);
        DeterministicRng rng = new DeterministicRng(7L);

        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ts.sampleTheta(null),
                "sampleTheta must reject null rng");

        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ts.update(new double[] { Double.NaN, 1.0 }, 1.0),
                "update must reject NaN feature");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ts.update(new double[] { 1.0, Double.POSITIVE_INFINITY }, 1.0),
                "update must reject infinite feature");
        TestAssert.assertEquals(0L, ts.steps(),
                "rejected updates must not increment step count");

        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ts.selectArm(new double[][] { { 1.0, 0.0 }, { Double.NaN, 0.0 } }, rng),
                "selectArm must reject NaN candidate feature");

        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ts.pairwiseWinProbability(new double[] { Double.NEGATIVE_INFINITY, 0.0 }, new double[] { 1.0, 0.0 }),
                "pairwiseWinProbability must reject infinite phiI");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ts.pairwiseWinProbability(new double[] { 1.0, 0.0 }, new double[] { 0.0, Double.NaN }),
                "pairwiseWinProbability must reject NaN phiJ");

        // Posterior must remain valid and finite after all rejected calls.
        double[] mean = ts.posteriorMean();
        TestAssert.assertFinite(mean[0], "posteriorMean[0] stays finite");
        TestAssert.assertFinite(mean[1], "posteriorMean[1] stays finite");
    }

    private static void testDisjointLinUcbRejectsNonFiniteInputs() {
        DisjointLinUcb ucb = new DisjointLinUcb(2, 2, 1.0, 1.0);

        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ucb.update(0, new double[] { Double.NaN, 0.5 }, 1.0),
                "update must reject NaN context");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ucb.update(1, new double[] { 0.5, Double.NEGATIVE_INFINITY }, 0.0),
                "update must reject infinite context");
        TestAssert.assertEquals(0L, ucb.totalSteps(),
                "rejected updates must not increment totalSteps");
        TestAssert.assertEquals(0, ucb.pulls(0),
                "rejected update must not increment arm 0 pulls");

        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> ucb.score(new double[][] { { 1.0, 0.0 }, { 0.0, Double.POSITIVE_INFINITY } }),
                "score must reject infinite arm context");

        // Design matrix and reward vector must remain valid after rejected calls.
        double[] theta = ucb.theta(0);
        TestAssert.assertNear(0.0, theta[0], 1e-12, "theta[0] unchanged after rejected updates");
        TestAssert.assertNear(0.0, theta[1], 1e-12, "theta[1] unchanged after rejected updates");
    }
}
