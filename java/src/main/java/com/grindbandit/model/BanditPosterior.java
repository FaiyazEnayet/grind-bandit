package com.grindbandit.model;

import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;

/**
 * Gaussian posterior over linear reward weights {@code theta ~ N(mean, precision^-1)},
 * matching {@code bandit.get_posterior} and {@code bandit.observe}.
 */
public final class BanditPosterior {

    public static final int DEFAULT_DIM = 5;
    public static final double DEFAULT_LAMBDA = 1.0;
    public static final double DEFAULT_SIGMA2 = 0.1;

    private double[] mean;
    private double[][] precision;
    private double[][] cachedCovariance;

    public BanditPosterior() {
        this(DEFAULT_DIM, DEFAULT_LAMBDA);
    }

    public BanditPosterior(int dim, double lambda) {
        MathGuards.requirePositiveInt(dim, "dim");
        MathGuards.requirePositive(lambda, "lambda");
        this.mean = VectorOps.zeros(dim);
        this.precision = MatrixOps.scaledIdentity(dim, lambda);
        this.cachedCovariance = null;
    }

    public BanditPosterior(double[] mean, double[][] precision) {
        MathGuards.requireFiniteVector(mean, "mean");
        MatrixOps.requireSquare(precision, "precision");
        MathGuards.requireMatchingDimension(mean, precision.length, "mean");
        this.mean = VectorOps.copy(mean);
        this.precision = MatrixOps.copy(precision);
        this.cachedCovariance = null;
    }

    public int dimension() {
        return mean.length;
    }

    public double[] mean() {
        return VectorOps.copy(mean);
    }

    public double[][] precision() {
        return MatrixOps.copy(precision);
    }

    public double[][] covariance() {
        if (cachedCovariance == null) {
            cachedCovariance = LinearSolver.inverse(precision);
        }
        return MatrixOps.copy(cachedCovariance);
    }

    public double[][] choleskyFactor() {
        return LinearSolver.cholesky(covariance());
    }

    /**
     * Bayesian linear regression update for one {@code (context, reward)} pair
     * matching {@code bandit.observe}.
     */
    public void observe(double[] context, double reward, double sigma2) {
        MathGuards.requireMatchingDimension(context, mean.length, "context");
        MathGuards.requireFiniteVector(context, "context");
        MathGuards.requireFinite(reward, "reward");
        MathGuards.requirePositive(sigma2, "sigma2");

        double[][] precNew = MatrixOps.copy(precision);
        MatrixOps.addOuterInPlace(precNew, context, 1.0 / sigma2);

        double[] rhs = MatrixOps.matVec(precision, mean);
        VectorOps.axpyInPlace(rhs, reward / sigma2, context);

        this.mean = LinearSolver.solve(precNew, rhs);
        this.precision = precNew;
        this.cachedCovariance = null;
    }

    public void observe(double[] context, double reward) {
        observe(context, reward, DEFAULT_SIGMA2);
    }

    public double expectedReward(double[] context) {
        MathGuards.requireMatchingDimension(context, mean.length, "context");
        return VectorOps.dot(mean, context);
    }

    public double scoreStdDev(double[] context) {
        MathGuards.requireMatchingDimension(context, mean.length, "context");
        double var = LinearSolver.stableQuadraticForm(covariance(), context);
        return var > 0.0 ? Math.sqrt(var) : 0.0;
    }

    public BanditPosterior copy() {
        return new BanditPosterior(mean, precision);
    }
}
