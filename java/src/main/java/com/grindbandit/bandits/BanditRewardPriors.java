package com.grindbandit.bandits;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Conjugate Bayesian posterior families for multi-armed bandit exploration:
 * Beta-Bernoulli, Normal-Inverse-Gamma (for Gaussian rewards), Gamma-Poisson
 * (for count rewards), and Dirichlet-Multinomial (for categorical outcomes).
 */
public final class BanditRewardPriors {

    private BanditRewardPriors() {
    }

    /**
     * Exact Beta(alpha, beta) conjugate posterior for Bernoulli rewards in {0, 1}.
     */
    public static final class BetaBernoulliPosterior {
        private double alpha;
        private double beta;
        private long observations;

        public BetaBernoulliPosterior(double priorAlpha, double priorBeta) {
            this.alpha = MathGuards.requirePositive(priorAlpha, "priorAlpha");
            this.beta = MathGuards.requirePositive(priorBeta, "priorBeta");
        }

        public void update(double reward) {
            MathGuards.requireClosedInterval(reward, 0.0, 1.0, "reward");
            this.alpha += reward;
            this.beta += (1.0 - reward);
            this.observations++;
        }

        public void updateDiscounted(double reward, double discountFactor) {
            MathGuards.requireOpenInterval(discountFactor, 0.0, 1.0, "discountFactor");
            MathGuards.requireClosedInterval(reward, 0.0, 1.0, "reward");
            this.alpha = discountFactor * this.alpha + reward;
            this.beta = discountFactor * this.beta + (1.0 - reward);
            this.observations++;
        }

        public double mean() {
            return alpha / (alpha + beta);
        }

        public double variance() {
            double s = alpha + beta;
            return (alpha * beta) / (s * s * (s + 1.0));
        }

        public double stdDev() {
            return Math.sqrt(variance());
        }

        public double mode() {
            if (alpha <= 1.0 || beta <= 1.0) {
                return mean();
            }
            return (alpha - 1.0) / (alpha + beta - 2.0);
        }

        public double sample(DeterministicRng rng) {
            double g1 = sampleGamma(alpha, rng);
            double g2 = sampleGamma(beta, rng);
            double sum = g1 + g2;
            return sum <= 0.0 ? mean() : g1 / sum;
        }

        public double optimisticBound(double zScore) {
            return MathGuards.clamp(mean() + zScore * stdDev(), 0.0, 1.0);
        }

        public double alpha() {
            return alpha;
        }

        public double beta() {
            return beta;
        }

        public long observations() {
            return observations;
        }

        public BetaBernoulliPosterior copy() {
            BetaBernoulliPosterior c = new BetaBernoulliPosterior(alpha, beta);
            c.observations = observations;
            return c;
        }
    }

    /**
     * Normal-Inverse-Gamma conjugate posterior for unknown mean and variance.
     */
    public static final class NormalGammaPosterior {
        private double mu;
        private double kappa;
        private double alpha;
        private double beta;
        private long observations;

        public NormalGammaPosterior(double mu0, double kappa0, double alpha0, double beta0) {
            this.mu = MathGuards.requireFinite(mu0, "mu0");
            this.kappa = MathGuards.requirePositive(kappa0, "kappa0");
            this.alpha = MathGuards.requirePositive(alpha0, "alpha0");
            this.beta = MathGuards.requirePositive(beta0, "beta0");
        }

        public void update(double reward) {
            MathGuards.requireFinite(reward, "reward");
            double nextKappa = kappa + 1.0;
            double diff = reward - mu;
            double nextMu = (kappa * mu + reward) / nextKappa;
            double nextAlpha = alpha + 0.5;
            double nextBeta = beta + 0.5 * (kappa * diff * diff) / nextKappa;
            this.mu = nextMu;
            this.kappa = nextKappa;
            this.alpha = nextAlpha;
            this.beta = nextBeta;
            this.observations++;
        }

        public double mean() {
            return mu;
        }

        public double expectedVariance() {
            if (alpha <= 1.0) {
                return Double.POSITIVE_INFINITY;
            }
            return beta / (alpha - 1.0);
        }

        public double sampleMean(DeterministicRng rng) {
            double precision = sampleGamma(alpha, rng) / beta;
            double std = Math.sqrt(1.0 / (kappa * Math.max(precision, 1e-12)));
            return mu + std * rng.nextGaussian();
        }

        public double posteriorStdDev() {
            double var = expectedVariance();
            return Double.isFinite(var) ? Math.sqrt(var / kappa) : 1.0;
        }

        public double mu() {
            return mu;
        }

        public double kappa() {
            return kappa;
        }

        public double alpha() {
            return alpha;
        }

        public double beta() {
            return beta;
        }

        public long observations() {
            return observations;
        }
    }

    /**
     * Gamma-Poisson conjugate posterior for non-negative count rewards.
     */
    public static final class GammaPoissonPosterior {
        private double shape;
        private double rate;
        private long observations;

        public GammaPoissonPosterior(double priorShape, double priorRate) {
            this.shape = MathGuards.requirePositive(priorShape, "priorShape");
            this.rate = MathGuards.requirePositive(priorRate, "priorRate");
        }

        public void update(double count) {
            MathGuards.requireNonNegative(count, "count");
            this.shape += count;
            this.rate += 1.0;
            this.observations++;
        }

        public double mean() {
            return shape / rate;
        }

        public double variance() {
            return shape / (rate * rate);
        }

        public double sample(DeterministicRng rng) {
            return sampleGamma(shape, rng) / rate;
        }

        public double shape() {
            return shape;
        }

        public double rate() {
            return rate;
        }

        public long observations() {
            return observations;
        }
    }

    /**
     * Dirichlet-Multinomial posterior for discrete categorical outcome distributions.
     */
    public static final class DirichletPosterior {
        private final double[] alphas;
        private long observations;

        public DirichletPosterior(double[] priorAlphas) {
            MathGuards.requireNonEmpty(priorAlphas, "priorAlphas");
            this.alphas = new double[priorAlphas.length];
            for (int i = 0; i < priorAlphas.length; i++) {
                this.alphas[i] = MathGuards.requirePositive(priorAlphas[i], "priorAlphas[" + i + "]");
            }
        }

        public void update(int category) {
            if (category < 0 || category >= alphas.length) {
                throw new IndexOutOfBoundsException("category=" + category);
            }
            alphas[category] += 1.0;
            observations++;
        }

        public double[] mean() {
            double total = 0.0;
            for (double a : alphas) {
                total += a;
            }
            double[] out = new double[alphas.length];
            for (int i = 0; i < alphas.length; i++) {
                out[i] = alphas[i] / total;
            }
            return out;
        }

        public double[] sample(DeterministicRng rng) {
            double[] out = new double[alphas.length];
            double total = 0.0;
            for (int i = 0; i < alphas.length; i++) {
                out[i] = sampleGamma(alphas[i], rng);
                total += out[i];
            }
            if (total <= 0.0) {
                return mean();
            }
            for (int i = 0; i < alphas.length; i++) {
                out[i] /= total;
            }
            return out;
        }

        public double expectedReward(double[] payoffVector) {
            MathGuards.requireMatchingDimension(payoffVector, alphas.length, "payoffVector");
            double[] m = mean();
            double sum = 0.0;
            for (int i = 0; i < alphas.length; i++) {
                sum += m[i] * payoffVector[i];
            }
            return sum;
        }

        public int numCategories() {
            return alphas.length;
        }

        public long observations() {
            return observations;
        }
    }

    /**
     * Marsaglia and Tsang (2000) exact Gamma(shape, 1) sampler for any positive shape.
     */
    public static double sampleGamma(double shape, DeterministicRng rng) {
        MathGuards.requirePositive(shape, "shape");
        if (shape < 1.0) {
            double u = Math.max(1e-15, rng.nextDouble());
            return sampleGamma(shape + 1.0, rng) * Math.pow(u, 1.0 / shape);
        }
        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.sqrt(9.0 * d);
        while (true) {
            double x = rng.nextGaussian();
            double v = 1.0 + c * x;
            if (v <= 0.0) {
                continue;
            }
            v = v * v * v;
            double u = Math.max(1e-15, rng.nextDouble());
            if (u < 1.0 - 0.0331 * x * x * x * x) {
                return d * v;
            }
            if (Math.log(u) < 0.5 * x * x + d * (1.0 - v + Math.log(v))) {
                return d * v;
            }
        }
    }

    /**
     * Normal credible interval for a scalar posterior mean and standard deviation.
     */
    public static double[] credibleInterval(double mean, double stdDev, double alpha) {
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        double z = SpecialFunctions.normInv(1.0 - 0.5 * alpha);
        return DescriptiveStats.normalCi(mean, stdDev, z);
    }
}
