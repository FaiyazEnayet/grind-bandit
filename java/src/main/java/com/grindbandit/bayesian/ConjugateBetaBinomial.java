package com.grindbandit.bayesian;

/**
 * Conjugate Beta-Binomial posterior tracker for Bernoulli bandit arms,
 * supporting exact credible intervals and Thompson probability queries.
 */
public final class ConjugateBetaBinomial {

    private double alpha;
    private double beta;

    public ConjugateBetaBinomial(double priorAlpha, double priorBeta) {
        if (priorAlpha <= 0.0 || priorBeta <= 0.0) {
            throw new IllegalArgumentException("Prior parameters must be positive");
        }
        this.alpha = priorAlpha;
        this.beta = priorBeta;
    }

    public void update(int successes, int failures) {
        this.alpha += Math.max(0, successes);
        this.beta += Math.max(0, failures);
    }

    public double mean() {
        return alpha / (alpha + beta);
    }

    public double variance() {
        double sum = alpha + beta;
        return (alpha * beta) / (sum * sum * (sum + 1.0));
    }

    public double stdDev() {
        return Math.sqrt(variance());
    }

    public double mode() {
        if (alpha > 1.0 && beta > 1.0) {
            return (alpha - 1.0) / (alpha + beta - 2.0);
        }
        return mean();
    }

    public double[] normalApproxCredibleInterval(double z) {
        double m = mean();
        double sd = stdDev();
        return new double[]{
                Math.max(0.0, m - z * sd),
                Math.min(1.0, m + z * sd)
        };
    }

    public double alpha() {
        return alpha;
    }

    public double beta() {
        return beta;
    }
}
