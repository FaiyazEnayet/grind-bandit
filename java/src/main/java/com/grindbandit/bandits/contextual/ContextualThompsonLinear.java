package com.grindbandit.bandits.contextual;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;

/**
 * Shared-parameter Linear Thompson Sampling (Agrawal and Goyal 2013) with
 * Bayesian linear Gaussian posterior updates and exact Cholesky sampling.
 */
public final class ContextualThompsonLinear {

    private final int featureDim;
    private final double lambda;
    private final double explorationScale;
    private final double[][] precisionB;
    private final double[] rewardF;
    private long steps;

    public ContextualThompsonLinear(int featureDim, double lambda, double explorationScale) {
        this.featureDim = MathGuards.requirePositiveInt(featureDim, "featureDim");
        this.lambda = MathGuards.requirePositive(lambda, "lambda");
        this.explorationScale = MathGuards.requirePositive(explorationScale, "explorationScale");
        this.precisionB = MatrixOps.scaledIdentity(featureDim, lambda);
        this.rewardF = new double[featureDim];
    }

    public double[] posteriorMean() {
        return LinearSolver.solveSpd(precisionB, rewardF);
    }

    public double[][] posteriorCovariance() {
        return MatrixOps.scale(LinearSolver.inverseSpd(precisionB), explorationScale * explorationScale);
    }

    public double[] sampleTheta(DeterministicRng rng) {
        MathGuards.requireNonNull(rng, "rng");
        double[] mu = posteriorMean();
        double[][] cov = posteriorCovariance();
        double[][] chol = LinearSolver.cholesky(cov);
        double[] z = new double[featureDim];
        for (int i = 0; i < featureDim; i++) {
            z[i] = rng.nextGaussian();
        }
        double[] noise = MatrixOps.matVec(chol, z);
        return VectorOps.add(mu, noise);
    }

    public int selectArm(double[][] candidateFeatures, DeterministicRng rng) {
        MathGuards.requireNonNull(candidateFeatures, "candidateFeatures");
        if (candidateFeatures.length == 0) {
            throw new IllegalArgumentException("candidateFeatures must not be empty");
        }
        double[] thetaTilde = sampleTheta(rng);
        int best = 0;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < candidateFeatures.length; i++) {
            MathGuards.requireMatchingDimension(candidateFeatures[i], featureDim, "candidateFeatures[" + i + "]");
            MathGuards.requireFiniteVector(candidateFeatures[i], "candidateFeatures[" + i + "]");
            double s = VectorOps.dot(thetaTilde, candidateFeatures[i]);
            if (s > bestScore) {
                bestScore = s;
                best = i;
            }
        }
        return best;
    }

    /**
     * Exact posterior probability that candidate i beats candidate j under the
     * current Gaussian linear posterior.
     */
    public double pairwiseWinProbability(double[] phiI, double[] phiJ) {
        MathGuards.requireMatchingDimension(phiI, featureDim, "phiI");
        MathGuards.requireFiniteVector(phiI, "phiI");
        MathGuards.requireMatchingDimension(phiJ, featureDim, "phiJ");
        MathGuards.requireFiniteVector(phiJ, "phiJ");
        double[] d = VectorOps.sub(phiI, phiJ);
        double[] mu = posteriorMean();
        double meanDiff = VectorOps.dot(mu, d);
        double varDiff = LinearSolver.stableQuadraticForm(posteriorCovariance(), d);
        if (varDiff <= 1e-18) {
            return meanDiff > 0.0 ? 1.0 : (meanDiff < 0.0 ? 0.0 : 0.5);
        }
        return com.grindbandit.math.SpecialFunctions.normCdf(meanDiff / Math.sqrt(varDiff));
    }

    public void update(double[] features, double reward) {
        MathGuards.requireMatchingDimension(features, featureDim, "features");
        MathGuards.requireFiniteVector(features, "features");
        MathGuards.requireFinite(reward, "reward");
        MatrixOps.addOuterInPlace(precisionB, features, 1.0);
        VectorOps.axpyInPlace(rewardF, reward, features);
        steps++;
    }

    public double lambda() {
        return lambda;
    }

    public double explorationScale() {
        return explorationScale;
    }

    public long steps() {
        return steps;
    }
}
