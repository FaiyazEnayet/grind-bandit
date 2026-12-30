package com.grindbandit.ope.advanced;

/**
 * Switch-DR off-policy estimator blending Doubly Robust (DR) for moderate
 * importance weights with Direct Method (DM) when weights exceed threshold tau.
 */
public final class SwitchDrEstimator {

    public static final class SwitchDrResult {
        public final double estimate;
        public final double standardError;
        public final double switchedFraction;
        public final double tau;

        public SwitchDrResult(double estimate, double standardError, double switchedFraction, double tau) {
            this.estimate = estimate;
            this.standardError = standardError;
            this.switchedFraction = switchedFraction;
            this.tau = tau;
        }
    }

    private SwitchDrEstimator() {}

    public static SwitchDrResult estimate(
            double[] rewards,
            double[] targetProbs,
            double[] loggingProbs,
            double[] predictedLogged,
            double[] predictedTargetValue,
            double tau) {
        int n = rewards.length;
        double[] psi = new double[n];
        int switched = 0;

        for (int i = 0; i < n; i++) {
            double w = targetProbs[i] / Math.max(1e-12, loggingProbs[i]);
            if (w <= tau) {
                psi[i] = predictedTargetValue[i] + w * (rewards[i] - predictedLogged[i]);
            } else {
                psi[i] = predictedTargetValue[i];
                switched++;
            }
        }
        double mean = 0.0;
        for (double v : psi) mean += v;
        mean /= Math.max(1, n);

        double var = 0.0;
        if (n > 1) {
            for (double v : psi) {
                double d = v - mean;
                var += d * d;
            }
            var /= (n - 1);
        }
        double se = n > 0 ? Math.sqrt(var / n) : 0.0;
        return new SwitchDrResult(mean, se, n > 0 ? (double) switched / n : 0.0, tau);
    }

    public static SwitchDrResult selectOptimalTau(
            double[] rewards,
            double[] targetProbs,
            double[] loggingProbs,
            double[] predictedLogged,
            double[] predictedTargetValue,
            double[] tauGrid) {
        SwitchDrResult best = null;
        double bestBound = Double.POSITIVE_INFINITY;
        for (double tau : tauGrid) {
            SwitchDrResult res = estimate(
                    rewards, targetProbs, loggingProbs, predictedLogged, predictedTargetValue, tau);
            double biasProxy = res.switchedFraction * 0.5;
            double mseProxy = biasProxy * biasProxy + res.standardError * res.standardError;
            if (mseProxy < bestBound) {
                bestBound = mseProxy;
                best = res;
            }
        }
        return best;
    }
}
