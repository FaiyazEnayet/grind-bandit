package com.grindbandit.bayesian;

/**
 * Conjugate Normal-Inverse-Gamma posterior for Gaussian reward arms with
 * unknown mean and unknown variance.
 */
public final class ConjugateNormalInverseGamma {

    private double mu;
    private double kappa;
    private double alpha;
    private double beta;

    public ConjugateNormalInverseGamma(double mu0, double kappa0, double alpha0, double beta0) {
        this.mu = mu0;
        this.kappa = Math.max(1e-6, kappa0);
        this.alpha = Math.max(1e-6, alpha0);
        this.beta = Math.max(1e-6, beta0);
    }

    public void update(double observation) {
        double newKappa = kappa + 1.0;
        double diff = observation - mu;
        mu = (kappa * mu + observation) / newKappa;
        alpha += 0.5;
        beta += 0.5 * (kappa * diff * diff) / newKappa;
        kappa = newKappa;
    }

    public double posteriorMean() {
        return mu;
    }

    public double expectedVariance() {
        return alpha > 1.0 ? beta / (alpha - 1.0) : beta;
    }

    public double predictiveVariance() {
        return expectedVariance() * (1.0 + 1.0 / kappa);
    }
}
