package com.grindbandit;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.StableHash;
import com.grindbandit.math.VectorOps;
import java.util.List;

/**
 * Unit and property tests for math primitives, linear algebra, RNG, and hashing.
 */
public final class MathTest {

    private MathTest() {
    }

    public static void runAll() {
        testMathGuards();
        testSpecialFunctions();
        testVectorOps();
        testMatrixOps();
        testLinearSolver();
        testDescriptiveStats();
        testDeterministicRng();
        testStableHash();
    }

    private static void testMathGuards() {
        TestAssert.assertNear(0.5, MathGuards.clamp(0.5, 0.0, 1.0), 1e-15, "clamp interior");
        TestAssert.assertNear(0.0, MathGuards.clamp(-2.0, 0.0, 1.0), 1e-15, "clamp low");
        TestAssert.assertNear(1.0, MathGuards.clamp(2.0, 0.0, 1.0), 1e-15, "clamp high");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> MathGuards.requireFinite(Double.NaN, "x"), "reject NaN");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> MathGuards.requireFinite(Double.POSITIVE_INFINITY, "x"), "reject inf");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> MathGuards.requireProbability(1.01, "p"), "reject p>1");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> MathGuards.requireProbability(-0.01, "p"), "reject p<0");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> MathGuards.requireOpenUnitLeft(0.0, "mu"), "reject zero propensity");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> MathGuards.requireBinaryOutcome(0.5, "y"), "reject non-binary outcome");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> MathGuards.requirePositive(0.0, "v"), "reject zero positive");
        TestAssert.assertTrue(MathGuards.approxEqual(1.0, 1.0 + 1e-12, 1e-9), "approxEqual true");
        TestAssert.assertFalse(MathGuards.approxEqual(1.0, 1.01, 1e-6), "approxEqual false");
        TestAssert.assertNear(1.0, MathGuards.validateProbabilityDistribution(
                java.util.Map.of("a", 0.2, "b", 0.3, "c", 0.5), 1e-9, "dist"), 1e-12, "valid dist sum");
    }

    private static void testSpecialFunctions() {
        TestAssert.assertNear(0.0, SpecialFunctions.erf(0.0), 1e-12, "erf(0)");
        TestAssert.assertNear(0.8427007929497149, SpecialFunctions.erf(1.0), 1e-7, "erf(1)");
        TestAssert.assertNear(-SpecialFunctions.erf(1.2), SpecialFunctions.erf(-1.2), 1e-12, "erf odd");
        TestAssert.assertNear(0.5, SpecialFunctions.normCdf(0.0), 1e-12, "normCdf(0)");
        TestAssert.assertNear(0.975, SpecialFunctions.normCdf(SpecialFunctions.CI_95_Z), 1e-7, "normCdf(1.96)");
        for (double p : new double[]{0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99}) {
            double z = SpecialFunctions.normInv(p);
            double roundTrip = SpecialFunctions.normCdf(z);
            TestAssert.assertNear(p, roundTrip, 1e-6, "normInv/normCdf roundtrip p=" + p);
        }
        TestAssert.assertNear(0.5, SpecialFunctions.sigmoid(0.0), 1e-15, "sigmoid(0)");
        TestAssert.assertNear(0.0, SpecialFunctions.logit(0.5), 1e-15, "logit(0.5)");
        for (double p : new double[]{0.05, 0.2, 0.5, 0.8, 0.95}) {
            TestAssert.assertNear(p, SpecialFunctions.sigmoid(SpecialFunctions.logit(p)), 1e-12, "sigmoid/logit");
        }
        double[] logits = {1000.0, 1001.0, 1002.0};
        double[] sm = SpecialFunctions.softmax(logits);
        TestAssert.assertNear(1.0, VectorOps.sum(sm), 1e-12, "softmax overflow safe sum");
        TestAssert.assertTrue(sm[2] > sm[1] && sm[1] > sm[0], "softmax ordering");
        double bce = SpecialFunctions.binaryCrossEntropy(0.5, 1.0, 1e-12);
        TestAssert.assertNear(Math.log(2.0), bce, 1e-12, "bce(0.5, 1)");
    }

    private static void testVectorOps() {
        double[] a = {1.0, 2.0, 3.0};
        double[] b = {4.0, -1.0, 2.0};
        TestAssert.assertNear(8.0, VectorOps.dot(a, b), 1e-12, "dot");
        TestAssert.assertNear(8.0, VectorOps.dotKahan(a, b), 1e-12, "dotKahan");
        TestAssert.assertArrayNear(new double[]{5.0, 1.0, 5.0}, VectorOps.add(a, b), 1e-12, "add");
        TestAssert.assertArrayNear(new double[]{-3.0, 3.0, 1.0}, VectorOps.sub(a, b), 1e-12, "sub");
        TestAssert.assertNear(Math.sqrt(14.0), VectorOps.norm2(a), 1e-12, "norm2");
        TestAssert.assertNear(6.0, VectorOps.norm1(a), 1e-12, "norm1");
        TestAssert.assertNear(3.0, VectorOps.normInf(a), 1e-12, "normInf");
        TestAssert.assertEquals(2, VectorOps.argmax(a), "argmax");
        TestAssert.assertEquals(1, VectorOps.argmin(b), "argmin");
        double[] norm = VectorOps.normalize(a);
        TestAssert.assertNear(1.0, VectorOps.norm2(norm), 1e-12, "normalized norm2");
    }

    private static void testMatrixOps() {
        double[][] id = MatrixOps.identity(3);
        TestAssert.assertNear(3.0, MatrixOps.trace(id), 1e-12, "trace identity");
        TestAssert.assertTrue(MatrixOps.isSymmetric(id, 1e-12), "identity symmetric");
        double[][] a = {{1.0, 2.0}, {3.0, 4.0}};
        double[][] b = {{2.0, 0.0}, {1.0, 2.0}};
        double[][] ab = MatrixOps.matMul(a, b);
        TestAssert.assertArrayNear(new double[]{4.0, 4.0}, ab[0], 1e-12, "matMul row 0");
        TestAssert.assertArrayNear(new double[]{10.0, 8.0}, ab[1], 1e-12, "matMul row 1");
        double[] x = {1.0, -1.0};
        double[][] spd = {{4.0, 1.0}, {1.0, 3.0}};
        TestAssert.assertNear(5.0, MatrixOps.quadraticForm(x, spd, x), 1e-12, "quadraticForm");
        double[][] sym = MatrixOps.symmetrize(a);
        TestAssert.assertTrue(MatrixOps.isSymmetric(sym, 1e-12), "symmetrize");
    }

    private static void testLinearSolver() {
        double[][] spd = {{4.0, 2.0, 0.6}, {2.0, 5.0, 1.0}, {0.6, 1.0, 3.0}};
        double[] b = {1.0, 2.0, 3.0};
        double[] x = LinearSolver.solveSpd(spd, b);
        double[] ax = MatrixOps.matVec(spd, x);
        TestAssert.assertArrayNear(b, ax, 1e-11, "solveSpd residual");
        double[] xGen = LinearSolver.solve(spd, b);
        TestAssert.assertArrayNear(x, xGen, 1e-11, "solve matches solveSpd");
        double[][] inv = LinearSolver.inverseSpd(spd);
        double[][] prod = MatrixOps.matMul(spd, inv);
        double[][] id = MatrixOps.identity(3);
        TestAssert.assertNear(0.0, MatrixOps.maxAbsDiff(prod, id), 1e-11, "spd * inv == I");
        double logDet = LinearSolver.logDetSpd(spd);
        TestAssert.assertFinite(logDet, "logDet finite");
        TestAssert.assertTrue(logDet > 0.0, "logDet positive for this spd");

        double[][] xMat = {{1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}};
        double[] y = {1.0, 3.0, 5.0, 7.0};
        double[] w = LinearSolver.solveRidge(xMat, y, 1e-8);
        TestAssert.assertNear(1.0, w[0], 1e-5, "ridge intercept");
        TestAssert.assertNear(2.0, w[1], 1e-5, "ridge slope");
    }

    private static void testDescriptiveStats() {
        double[] v = {2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};
        TestAssert.assertNear(5.0, DescriptiveStats.mean(v), 1e-12, "mean");
        TestAssert.assertNear(4.0, DescriptiveStats.populationVariance(v), 1e-12, "popVar");
        TestAssert.assertNear(2.0, DescriptiveStats.populationStdDev(v), 1e-12, "popSd");
        TestAssert.assertNear(4.5, DescriptiveStats.median(v), 1e-12, "median");
        TestAssert.assertNear(4.0, DescriptiveStats.kishEss(new double[]{1.0, 1.0, 1.0, 1.0}), 1e-12, "uniform ESS");
        TestAssert.assertNear(1.0, DescriptiveStats.kishEss(new double[]{10.0, 0.0, 0.0, 0.0}), 1e-12, "degenerate ESS");
        double[] x = {1.0, 2.0, 3.0, 4.0, 5.0};
        double[] y = {2.0, 4.0, 6.0, 8.0, 10.0};
        TestAssert.assertNear(1.0, DescriptiveStats.pearsonCorrelation(x, y), 1e-12, "perfect corr");
    }

    private static void testDeterministicRng() {
        DeterministicRng r1 = new DeterministicRng(12345L);
        DeterministicRng r2 = new DeterministicRng(12345L);
        for (int i = 0; i < 50; i++) {
            TestAssert.assertNear(r1.nextDouble(), r2.nextDouble(), 0.0, "rng bitwise reproducibility");
        }
        double sum = 0.0;
        for (int i = 0; i < 5000; i++) {
            sum += r1.nextGaussian();
        }
        TestAssert.assertNear(0.0, sum / 5000.0, 0.1, "gaussian sample mean near 0");
    }

    private static void testStableHash() {
        String h1 = StableHash.sha256Hex("grind-bandit");
        String h2 = StableHash.sha256Hex("grind-bandit");
        TestAssert.assertEquals(64, h1.length(), "sha256 hex length");
        TestAssert.assertEquals(h1, h2, "sha256 deterministic");
        int f1 = StableHash.hashBucket("learner-1", 5);
        TestAssert.assertInRange(f1, 0, 4, "hashBucket in range");
        StableHash.FoldAssignment fa = StableHash.assignFolds(new String[]{"a", "b", "c", "d", "e"}, 3);
        TestAssert.assertEquals(5, fa.folds().length, "assignFolds length");
        TestAssert.assertEquals(StableHash.hashBucket("a", 3),
                StableHash.hashBucket("a", 3), "hashBucket deterministic");
    }
}
