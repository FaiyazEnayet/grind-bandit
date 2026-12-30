package com.grindbandit.algorithms;

import com.grindbandit.mastery.ContextExtractor;
import com.grindbandit.mastery.MasteryModel;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Disjoint-and-shared Hybrid LinUCB policy following Li et al. (2010),
 * Algorithm 2. Captures both global context effects shared across problems and
 * per-difficulty/per-arm linear offsets.
 */
public final class HybridLinUcbPolicy implements BanditPolicy {

    private final int sharedDim;
    private final int armDim;
    private final double alpha;
    private final double lambda;

    private double[][] a0;
    private double[] b0;
    private final Map<String, double[][]> armA = new HashMap<>();
    private final Map<String, double[][]> armB = new HashMap<>();
    private final Map<String, double[]> armVecB = new HashMap<>();

    public HybridLinUcbPolicy(int sharedDim, int armDim, double alpha, double lambda) {
        this.sharedDim = MathGuards.requirePositiveInt(sharedDim, "sharedDim");
        this.armDim = MathGuards.requirePositiveInt(armDim, "armDim");
        this.alpha = MathGuards.requireNonNegative(alpha, "alpha");
        this.lambda = MathGuards.requirePositive(lambda, "lambda");
        reset();
    }

    public static HybridLinUcbPolicy defaultConfig(double alpha) {
        return new HybridLinUcbPolicy(ContextExtractor.DIMENSION, 3, alpha, 1.0);
    }

    @Override
    public String name() {
        return "hybrid_linucb";
    }

    private String armKey(Problem p) {
        return p.difficulty().label();
    }

    private double[] armFeatures(Problem p) {
        return switch (p.difficulty()) {
            case EASY -> new double[] {1.0, 0.0, 0.0};
            case MEDIUM -> new double[] {0.0, 1.0, 0.0};
            case HARD -> new double[] {0.0, 0.0, 1.0};
        };
    }

    public double score(String key, double[] z, double[] x) {
        double[][] a0Inv = LinearSolver.inverseSpd(a0);
        double[] betaHat = MatrixOps.matVec(a0Inv, b0);

        double[][] aa = armA.computeIfAbsent(key, k -> MatrixOps.scaledIdentity(armDim, lambda));
        double[][] ba = armB.computeIfAbsent(key, k -> MatrixOps.zeros(armDim, sharedDim));
        double[] vecB = armVecB.computeIfAbsent(key, k -> VectorOps.zeros(armDim));

        double[][] aaInv = LinearSolver.inverseSpd(aa);
        double[] thetaPart = VectorOps.sub(vecB, MatrixOps.matVec(ba, betaHat));
        double[] thetaHat = MatrixOps.matVec(aaInv, thetaPart);

        double mean = VectorOps.dot(z, betaHat) + VectorOps.dot(x, thetaHat);

        double[] a0InvZ = MatrixOps.matVec(a0Inv, z);
        double[] baA0InvZ = MatrixOps.matVec(ba, a0InvZ);
        double[] aaInvX = MatrixOps.matVec(aaInv, x);
        double[] baTaaInvX = MatrixOps.transposeMatVec(ba, aaInvX);

        double s1 = VectorOps.dot(z, a0InvZ);
        double s2 = -2.0 * VectorOps.dot(a0InvZ, baTaaInvX);
        double s3 = VectorOps.dot(x, aaInvX);
        double s4 = VectorOps.dot(baA0InvZ, MatrixOps.matVec(aaInv, baA0InvZ));
        double s = Math.max(0.0, s1 + s2 + s3 + s4);

        return mean + alpha * Math.sqrt(s);
    }

    @Override
    public Problem select(
            List<Problem> candidates,
            BanditState state,
            double nowSeconds,
            double budgetMinutes,
            long seed) {
        if (candidates == null || candidates.isEmpty()) {
            return null;
        }
        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();
        Map<String, Double> snap = MasteryModel.masteryMap(state, nowSeconds);
        Problem best = ordered.get(0);
        double bestScore = score(
                armKey(best),
                ContextExtractor.extractV2(best, state, nowSeconds, snap),
                armFeatures(best));
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = score(
                    armKey(p),
                    ContextExtractor.extractV2(p, state, nowSeconds, snap),
                    armFeatures(p));
            if (s > bestScore) {
                bestScore = s;
                best = p;
            }
        }
        return best;
    }

    public void observeHybrid(String key, double[] z, double[] x, double reward) {
        MathGuards.requireMatchingDimension(z, sharedDim, "z");
        MathGuards.requireMatchingDimension(x, armDim, "x");
        MathGuards.requireFinite(reward, "reward");

        double[][] aa = armA.computeIfAbsent(key, k -> MatrixOps.scaledIdentity(armDim, lambda));
        double[][] ba = armB.computeIfAbsent(key, k -> MatrixOps.zeros(armDim, sharedDim));
        double[] vecB = armVecB.computeIfAbsent(key, k -> VectorOps.zeros(armDim));

        double[][] aaInv = LinearSolver.inverseSpd(aa);
        double[][] btAaInv = MatrixOps.matMul(MatrixOps.transpose(ba), aaInv);
        a0 = MatrixOps.add(a0, MatrixOps.matMul(btAaInv, ba));
        b0 = VectorOps.add(b0, MatrixOps.matVec(btAaInv, vecB));

        MatrixOps.addOuterInPlace(aa, x, 1.0);
        for (int i = 0; i < armDim; i++) {
            for (int j = 0; j < sharedDim; j++) {
                ba[i][j] += x[i] * z[j];
            }
            vecB[i] += reward * x[i];
        }

        double[][] newAaInv = LinearSolver.inverseSpd(aa);
        double[][] newBtAaInv = MatrixOps.matMul(MatrixOps.transpose(ba), newAaInv);
        MatrixOps.addOuterInPlace(a0, z, 1.0);
        a0 = MatrixOps.sub(a0, MatrixOps.matMul(newBtAaInv, ba));
        VectorOps.axpyInPlace(b0, reward, z);
        b0 = VectorOps.sub(b0, MatrixOps.matVec(newBtAaInv, vecB));
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        if (context == null || context.length != sharedDim) {
            return;
        }
        double[] armX = new double[armDim];
        armX[Math.abs(problemId) % armDim] = 1.0;
        observeHybrid("arm_" + (Math.abs(problemId) % armDim), context, armX, reward);
    }

    @Override
    public void reset() {
        this.a0 = MatrixOps.scaledIdentity(sharedDim, lambda);
        this.b0 = VectorOps.zeros(sharedDim);
        armA.clear();
        armB.clear();
        armVecB.clear();
    }
}
