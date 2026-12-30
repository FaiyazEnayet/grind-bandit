package com.grindbandit.bandits;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * Adversarial multi-armed bandit algorithms: EXP3, EXP3.P (high-probability
 * regret bound), EXP3-IX (implicit exploration), and Hedge (full-information).
 */
public final class AdversarialBandits {

    private AdversarialBandits() {
    }

    public interface AdversarialPolicy {
        int selectArm(DeterministicRng rng);
        double[] probabilities();
        void update(int arm, double reward);
        String name();
        int numArms();
        long steps();
    }

    /**
     * Classic EXP3 with uniform exploration mixing parameter gamma.
     */
    public static final class Exp3 implements AdversarialPolicy {
        private final int numArms;
        private final double gamma;
        private final double[] logWeights;
        private double[] lastProbs;
        private long steps;

        public Exp3(int numArms, double gamma) {
            this.numArms = MathGuards.requireAtLeast(numArms, 2, "numArms");
            this.gamma = MathGuards.requireOpenInterval(gamma, 0.0, 1.0, "gamma");
            this.logWeights = new double[numArms];
            this.lastProbs = computeProbs();
        }

        private double[] computeProbs() {
            double maxLog = VectorOps.max(logWeights);
            double sum = 0.0;
            double[] w = new double[numArms];
            for (int i = 0; i < numArms; i++) {
                w[i] = Math.exp(logWeights[i] - maxLog);
                sum += w[i];
            }
            double[] probs = new double[numArms];
            for (int i = 0; i < numArms; i++) {
                probs[i] = (1.0 - gamma) * (w[i] / sum) + (gamma / numArms);
            }
            return probs;
        }

        @Override
        public int selectArm(DeterministicRng rng) {
            lastProbs = computeProbs();
            return sampleCategorical(lastProbs, rng);
        }

        @Override
        public double[] probabilities() {
            return lastProbs.clone();
        }

        @Override
        public void update(int arm, double reward) {
            checkArm(arm, numArms);
            MathGuards.requireClosedInterval(reward, 0.0, 1.0, "reward");
            double p = Math.max(1e-12, lastProbs[arm]);
            double xHat = reward / p;
            logWeights[arm] += (gamma / numArms) * xHat;
            recenter(logWeights);
            steps++;
            lastProbs = computeProbs();
        }

        @Override
        public String name() {
            return "EXP3(gamma=" + gamma + ")";
        }

        @Override
        public int numArms() {
            return numArms;
        }

        @Override
        public long steps() {
            return steps;
        }
    }

    /**
     * EXP3.P adding an explicit exploration bonus beta / p_i to guarantee
     * high-probability adversarial regret bounds.
     */
    public static final class Exp3P implements AdversarialPolicy {
        private final int numArms;
        private final double gamma;
        private final double beta;
        private final double eta;
        private final double[] logWeights;
        private double[] lastProbs;
        private long steps;

        public Exp3P(int numArms, double gamma, double beta, double eta) {
            this.numArms = MathGuards.requireAtLeast(numArms, 2, "numArms");
            this.gamma = MathGuards.requireOpenInterval(gamma, 0.0, 1.0, "gamma");
            this.beta = MathGuards.requireNonNegative(beta, "beta");
            this.eta = MathGuards.requirePositive(eta, "eta");
            this.logWeights = new double[numArms];
            this.lastProbs = computeProbs();
        }

        private double[] computeProbs() {
            double maxLog = VectorOps.max(logWeights);
            double sum = 0.0;
            double[] w = new double[numArms];
            for (int i = 0; i < numArms; i++) {
                w[i] = Math.exp(logWeights[i] - maxLog);
                sum += w[i];
            }
            double[] probs = new double[numArms];
            for (int i = 0; i < numArms; i++) {
                probs[i] = (1.0 - gamma) * (w[i] / sum) + (gamma / numArms);
            }
            return probs;
        }

        @Override
        public int selectArm(DeterministicRng rng) {
            lastProbs = computeProbs();
            return sampleCategorical(lastProbs, rng);
        }

        @Override
        public double[] probabilities() {
            return lastProbs.clone();
        }

        @Override
        public void update(int arm, double reward) {
            checkArm(arm, numArms);
            MathGuards.requireClosedInterval(reward, 0.0, 1.0, "reward");
            for (int i = 0; i < numArms; i++) {
                double p = Math.max(1e-12, lastProbs[i]);
                double est = (i == arm ? reward / p : 0.0) + (beta / p);
                logWeights[i] += eta * est;
            }
            recenter(logWeights);
            steps++;
            lastProbs = computeProbs();
        }

        @Override
        public String name() {
            return "EXP3.P(gamma=" + gamma + ",beta=" + beta + ")";
        }

        @Override
        public int numArms() {
            return numArms;
        }

        @Override
        public long steps() {
            return steps;
        }
    }

    /**
     * EXP3-IX (Neu 2015) using implicit exploration parameter gamma in the
     * loss-estimator denominator to reduce variance without explicit mixing.
     */
    public static final class Exp3Ix implements AdversarialPolicy {
        private final int numArms;
        private final double eta;
        private final double gamma;
        private final double[] logWeights;
        private double[] lastProbs;
        private long steps;

        public Exp3Ix(int numArms, double eta, double gamma) {
            this.numArms = MathGuards.requireAtLeast(numArms, 2, "numArms");
            this.eta = MathGuards.requirePositive(eta, "eta");
            this.gamma = MathGuards.requireNonNegative(gamma, "gamma");
            this.logWeights = new double[numArms];
            this.lastProbs = computeProbs();
        }

        private double[] computeProbs() {
            double maxLog = VectorOps.max(logWeights);
            double sum = 0.0;
            double[] w = new double[numArms];
            for (int i = 0; i < numArms; i++) {
                w[i] = Math.exp(logWeights[i] - maxLog);
                sum += w[i];
            }
            double[] probs = new double[numArms];
            for (int i = 0; i < numArms; i++) {
                probs[i] = w[i] / sum;
            }
            return probs;
        }

        @Override
        public int selectArm(DeterministicRng rng) {
            lastProbs = computeProbs();
            return sampleCategorical(lastProbs, rng);
        }

        @Override
        public double[] probabilities() {
            return lastProbs.clone();
        }

        @Override
        public void update(int arm, double reward) {
            checkArm(arm, numArms);
            MathGuards.requireClosedInterval(reward, 0.0, 1.0, "reward");
            double loss = 1.0 - reward;
            double lossHat = loss / (lastProbs[arm] + gamma);
            logWeights[arm] -= eta * lossHat;
            recenter(logWeights);
            steps++;
            lastProbs = computeProbs();
        }

        @Override
        public String name() {
            return "EXP3-IX(eta=" + eta + ",gamma=" + gamma + ")";
        }

        @Override
        public int numArms() {
            return numArms;
        }

        @Override
        public long steps() {
            return steps;
        }
    }

    /**
     * Full-information Hedge (Multiplicative Weights Update).
     */
    public static final class Hedge {
        private final int numArms;
        private final double eta;
        private final double[] logWeights;
        private long steps;

        public Hedge(int numArms, double eta) {
            this.numArms = MathGuards.requireAtLeast(numArms, 2, "numArms");
            this.eta = MathGuards.requirePositive(eta, "eta");
            this.logWeights = new double[numArms];
        }

        public double[] probabilities() {
            double maxLog = VectorOps.max(logWeights);
            double sum = 0.0;
            double[] out = new double[numArms];
            for (int i = 0; i < numArms; i++) {
                out[i] = Math.exp(logWeights[i] - maxLog);
                sum += out[i];
            }
            for (int i = 0; i < numArms; i++) {
                out[i] /= sum;
            }
            return out;
        }

        public void updateAll(double[] rewards) {
            MathGuards.requireMatchingDimension(rewards, numArms, "rewards");
            for (int i = 0; i < numArms; i++) {
                logWeights[i] += eta * MathGuards.requireFinite(rewards[i], "rewards[" + i + "]");
            }
            recenter(logWeights);
            steps++;
        }

        public int selectArm(DeterministicRng rng) {
            return sampleCategorical(probabilities(), rng);
        }

        public long steps() {
            return steps;
        }
    }

    private static void checkArm(int arm, int numArms) {
        if (arm < 0 || arm >= numArms) {
            throw new IndexOutOfBoundsException("arm=" + arm + " numArms=" + numArms);
        }
    }

    private static void recenter(double[] logWeights) {
        double max = VectorOps.max(logWeights);
        for (int i = 0; i < logWeights.length; i++) {
            logWeights[i] -= max;
        }
    }

    public static int sampleCategorical(double[] probs, DeterministicRng rng) {
        double u = rng.nextDouble();
        double cdf = 0.0;
        for (int i = 0; i < probs.length; i++) {
            cdf += probs[i];
            if (u <= cdf) {
                return i;
            }
        }
        return probs.length - 1;
    }
}
